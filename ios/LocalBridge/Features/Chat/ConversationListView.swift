import SwiftUI

struct ConversationListView: View {
    @Environment(AppModel.self) private var app
    @State private var conversations: [ConversationSummary] = []
    @State private var error: String?
    @State private var hasMore = false

    private static let pageSize = 100
    @State private var path: [ChatRoute] = []

    var body: some View {
        NavigationStack(path: $path) {
            Group {
                if !app.connection.isConnected && conversations.isEmpty {
                    NotConnectedView()
                } else if let error, conversations.isEmpty {
                    ContentUnavailableView {
                        Label("無法載入對話", systemImage: "exclamationmark.triangle")
                    } description: {
                        Text(error)
                    } actions: {
                        Button("重試") { Task { await load() } }
                    }
                } else if conversations.isEmpty {
                    ContentUnavailableView("還沒有對話", systemImage: "bubble.left",
                                           description: Text("點右上角開始新對話"))
                } else {
                    List {
                        if let error { Section { Text(error).font(.footnote).foregroundStyle(.red) } }
                        ForEach(conversations) { c in
                            NavigationLink(value: ChatRoute(conversationID: c.id)) {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(c.title).lineLimit(1)
                                    Text(c.preview).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                                    Text(c.updatedAt.date, style: .relative).font(.caption2).foregroundStyle(.tertiary)
                                }
                            }
                        }
                        .onDelete(perform: delete)
                        if hasMore {
                            Button("載入更早的對話") { Task { await loadMore() } }
                                .font(.footnote)
                                .frame(maxWidth: .infinity)
                        }
                    }
                    .refreshable { await load() }
                }
            }
            .navigationTitle("對話")
            .navigationDestination(for: ChatRoute.self) { route in
                ChatView(conversationID: route.conversationID)
            }
            .toolbar {
                ToolbarItem(placement: .topBarLeading) { StatusPill() }
                ToolbarItem(placement: .topBarTrailing) {
                    Button { path.append(ChatRoute(conversationID: nil)) } label: {
                        Image(systemName: "square.and.pencil")
                    }
                    .disabled(!app.connection.isConnected)
                }
            }
            .task(id: app.connection.isConnected) { await load() }
            .onChange(of: path) { _, newPath in
                if newPath.isEmpty { Task { await load() } }   // back from a chat: refresh order/previews
            }
        }
    }

    private func load() async {
        guard app.connection.isConnected else { return }
        do {
            conversations = try await app.rpc.call("conversations.list", ["limit": Self.pageSize],
                                                   as: ConversationList.self).conversations
            hasMore = conversations.count == Self.pageSize
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func loadMore() async {
        guard let last = conversations.last else { return }
        do {
            let page = try await app.rpc.call("conversations.list", ["limit": Self.pageSize, "before": last.updatedAt],
                                              as: ConversationList.self).conversations
            let known = Set(conversations.map(\.id))
            conversations += page.filter { !known.contains($0.id) }
            hasMore = page.count == Self.pageSize
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func delete(at offsets: IndexSet) {
        let ids = offsets.map { conversations[$0].id }
        conversations.remove(atOffsets: offsets)
        Task {
            do {
                for id in ids { _ = try await app.rpc.call("conversations.delete", ["id": id], as: OKResult.self) }
            } catch {
                await load()                      // show again what was not deleted
                self.error = "刪除失敗：\(error.localizedDescription)"
            }
        }
    }
}

struct ChatRoute: Hashable {
    let conversationID: String?
    let nonce = UUID()   // each "new chat" tap is a distinct destination
}
