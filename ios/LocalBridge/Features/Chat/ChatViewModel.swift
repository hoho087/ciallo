import Foundation
import Observation

/// Outcome of document retrieval for one answer.
enum RAGState: Equatable {
    case off                     // the question was sent without the document library
    case pending                 // retrieval requested, result not received yet
    case found(Int)              // n passages were given to the model
    case empty                   // nothing relevant above the similarity threshold
    case failed(String)          // retrieval raised an error

    init(status: String?, error: String?, count: Int) {
        switch status {
        case "ok": self = .found(count)
        case "empty": self = .empty
        case "error": self = .failed(error ?? "未知錯誤")
        default: self = .off
        }
    }
}

struct ChatMessage: Identifiable, Equatable {
    let id: String
    let role: String
    var content: String
    var reasoning: String
    var sources: [Source]
    var status: String      // streaming | done | error | cancelled | interrupted
    var error: String?
    var rag: RAGState
    var trace: [RetrievalStep]
    var truncated: Bool
    let createdAt: Int64

    init(_ dto: MessageDTO) {
        id = dto.id; role = dto.role; content = dto.content; reasoning = dto.reasoning
        sources = dto.sources; status = dto.status; error = dto.error
        rag = RAGState(status: dto.ragStatus, error: dto.ragError, count: dto.sources.count)
        trace = dto.ragTrace ?? []
        truncated = dto.truncated ?? false
        createdAt = dto.createdAt
    }

    init(id: String, role: String, content: String, status: String, rag: RAGState = .off, createdAt: Int64) {
        self.id = id; self.role = role; self.content = content; reasoning = ""
        sources = []; self.status = status; error = nil; self.rag = rag; trace = []; truncated = false
        self.createdAt = createdAt
    }
}

/// One conversation: loads history page by page, sends messages, applies streamed notifications.
@MainActor
@Observable
final class ChatViewModel {
    var conversationID: String?
    var title = "新對話"
    var messages: [ChatMessage] = []
    var hasOlder = false
    var loadingOlder = false
    var input = ""
    var useRAG = UserDefaults.standard.bool(forKey: "useRAG") {
        didSet { UserDefaults.standard.set(useRAG, forKey: "useRAG") }
    }
    var effort = UserDefaults.standard.string(forKey: "effort") ?? "off" {
        didSet { UserDefaults.standard.set(effort, forKey: "effort") }
    }
    var error: String?

    var isStreaming: Bool { messages.contains { $0.status == "streaming" } }

    @ObservationIgnored private var rpc: RPCClient?
    @ObservationIgnored private var subscription: UUID?
    @ObservationIgnored private var pollTask: Task<Void, Never>?
    @ObservationIgnored private var early: [String: [(String, Data)]] = [:]
    @ObservationIgnored private var sending = false
    /// Answers whose notifications we have received from the very first one. Only these are built
    /// from the stream; any other answer in progress is shown from server snapshots (polling),
    /// because a snapshot is up to a second old and stream pieces added to it would leave a gap.
    @ObservationIgnored private var live: Set<String> = []
    @ObservationIgnored private var olderCursor: Int64?
    @ObservationIgnored private var loadedOnce = false
    /// A message whose sending failed. It may have reached the server all the same, so sending
    /// the same text again reuses its id and the server does not store it twice.
    @ObservationIgnored private var failedSend: (text: String, clientID: String)?

    init(conversationID: String?) {
        self.conversationID = conversationID
    }

    func attach(_ rpc: RPCClient) {
        guard self.rpc !== rpc || subscription == nil else { return }
        self.rpc = rpc
        rpc.unsubscribe(subscription)
        subscription = rpc.subscribe { [weak self] method, params in self?.handle(method, params) }
    }

    func detach() {
        rpc?.unsubscribe(subscription)
        subscription = nil
        pollTask?.cancel()
    }

    /// Load (or refresh) the newest page. Messages already on screen from older pages are kept:
    /// the newest page is merged in by id, so a refresh never throws away history the user scrolled to.
    func load() async {
        guard let rpc, let conversationID else { return }
        // Called when the view (re)appears or the connection was replaced: pieces may have been missed.
        live.removeAll()
        do {
            let detail = try await rpc.call("conversations.get", ["id": conversationID], as: ConversationDetail.self)
            title = detail.conversation.title
            let page = detail.messages.map(ChatMessage.init)
            merge(page)
            if let failed = failedSend, detail.messages.contains(where: { $0.clientId == failed.clientID }) {
                // It did arrive; only the response was lost. The same text sent from now on is a new message.
                failedSend = nil
                if input == failed.text { input = "" }
            }
            if !loadedOnce {             // later refreshes must not move the cursor back to the newest page
                loadedOnce = true
                hasOlder = detail.hasMore ?? false
                olderCursor = detail.nextBefore
            }
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
        // An answer still generating on the server whose stream we are not receiving (we reconnected
        // mid-answer): poll until it finishes. Also after a failed load, which would otherwise leave
        // the answer "streaming" and the composer locked.
        if needsPolling, subscription != nil { startPolling() }
    }

    /// Fetch the page before the oldest loaded message.
    func loadOlder() async {
        guard let rpc, let conversationID, let cursor = olderCursor, !loadingOlder else { return }
        loadingOlder = true
        defer { loadingOlder = false }
        do {
            let detail = try await rpc.call("conversations.get", ["id": conversationID, "before": cursor],
                                            as: ConversationDetail.self)
            let known = Set(messages.map(\.id))
            messages.insert(contentsOf: detail.messages.map(ChatMessage.init).filter { !known.contains($0.id) }, at: 0)
            hasOlder = detail.hasMore ?? false
            olderCursor = detail.nextBefore
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func merge(_ page: [ChatMessage]) {
        for message in page {
            if let i = messages.firstIndex(where: { $0.id == message.id }) {
                messages[i] = message
            } else {
                messages.append(message)
            }
        }
        messages.sort { $0.createdAt < $1.createdAt }
    }

    func send() async {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let rpc, !text.isEmpty, !isStreaming, !sending else { return }
        sending = true
        defer { sending = false; early.removeAll() }
        input = ""
        var params: [String: Any] = ["content": text, "use_rag": useRAG, "reasoning_effort": effort]
        if let conversationID { params["conversation_id"] = conversationID }
        let clientID = failedSend?.text == text ? failedSend!.clientID : UUID().uuidString
        params["client_id"] = clientID
        do {
            let result = try await rpc.call("chat.send", params, as: SendResult.self)
            failedSend = nil
            if conversationID == nil { title = String(text.prefix(40)) }
            conversationID = result.conversationId
            if result.duplicate == true {        // answered, or being answered, since the first attempt
                await load()
                return
            }
            let sentAt = result.createdAt ?? Int64(Date().timeIntervalSince1970 * 1000)
            messages.append(ChatMessage(id: result.userMessageId, role: "user", content: text, status: "done",
                                        createdAt: sentAt))
            messages.append(ChatMessage(id: result.messageId, role: "assistant", content: "", status: "streaming",
                                        rag: useRAG ? .pending : .off, createdAt: sentAt + 1))
            error = nil
            live.insert(result.messageId)
            // Notifications can overtake the send() continuation on the main actor; replay them.
            for (method, params) in early.removeValue(forKey: result.messageId) ?? [] { handle(method, params) }
        } catch {
            input = input.isEmpty ? text : text + "\n" + input     // keep what was typed meanwhile
            failedSend = (text, clientID)
            self.error = error.localizedDescription
        }
    }

    func cancel() async {
        guard let rpc, let streaming = messages.last(where: { $0.status == "streaming" }) else { return }
        _ = try? await rpc.call("chat.cancel", ["message_id": streaming.id], as: CancelResult.self)
    }

    private var needsPolling: Bool { messages.contains { $0.status == "streaming" && !live.contains($0.id) } }

    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1.5))
                guard let self, !Task.isCancelled else { return }
                guard self.needsPolling else { return }
                await self.load()
            }
        }
    }

    private struct MessageRef: Decodable { let messageId: String }

    private func handle(_ method: String, _ params: Data) {
        guard let decoder = rpc?.decoder, method.hasPrefix("chat.") else { return }
        guard let id = (try? decoder.decode(MessageRef.self, from: params))?.messageId else { return }
        guard messages.contains(where: { $0.id == id }) else {
            if sending { early[id, default: []].append((method, params)) }
            return
        }
        guard live.contains(id) else {
            // Followed by polling: ignore the pieces, fetch the complete answer when it ends.
            if method == "chat.done" { Task { await load() } }
            return
        }
        switch method {
        case "chat.delta":
            guard let d = try? decoder.decode(ChatDelta.self, from: params),
                  let i = messages.firstIndex(where: { $0.id == d.messageId }) else { return }
            if let c = d.content { messages[i].content += c }
            if let r = d.reasoning { messages[i].reasoning += r }
        case "chat.retrieval":
            guard let step = try? decoder.decode(RetrievalStep.self, from: params),
                  let i = messages.firstIndex(where: { $0.id == id }) else { return }
            messages[i].trace.append(step)
        case "chat.sources":
            guard let s = try? decoder.decode(ChatSources.self, from: params),
                  let i = messages.firstIndex(where: { $0.id == s.messageId }) else { return }
            messages[i].sources = s.sources
            messages[i].rag = RAGState(status: s.status ?? "ok", error: s.error, count: s.sources.count)
        case "chat.done":
            guard let d = try? decoder.decode(ChatDone.self, from: params),
                  let i = messages.firstIndex(where: { $0.id == d.messageId }) else { return }
            messages[i].status = d.status
            messages[i].error = d.error
            if messages[i].rag == .pending { messages[i].rag = .off }     // ended before retrieval did
            live.remove(id)
        default:
            break
        }
    }
}
