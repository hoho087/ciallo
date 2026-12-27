import SwiftUI

@main
struct LocalBridgeApp: App {
    @State private var app = AppModel()
    @State private var alreadyPaired = false
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(app)
                .onOpenURL { url in
                    guard url.scheme == "localbridge" else { return }
                    // Any web page can open such a link: do not keep it around for a later pairing.
                    if app.record == nil { app.pendingPairingURI = url.absoluteString } else { alreadyPaired = true }
                }
                .alert("此裝置已經配對", isPresented: $alreadyPaired) {
                    Button("好", role: .cancel) {}
                } message: {
                    Text("若要改連另一台主機，請先到「連線」頁解除本機配對，再開啟配對連結。")
                }
        }
        .onChange(of: scenePhase) { _, phase in
            // iOS suspends the app (and its sockets) in the background; rebuild on return.
            if phase == .active { app.connection.resume() }
        }
    }
}

struct RootView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        if app.record == nil {
            PairingView()
        } else {
            TabView {
                ConversationListView()
                    .tabItem { Label("對話", systemImage: "bubble.left.and.bubble.right") }
                DocumentsView()
                    .tabItem { Label("文件", systemImage: "doc.text.magnifyingglass") }
                DevicesView()
                    .tabItem { Label("裝置", systemImage: "iphone.gen3") }
                ConnectionStatusView()
                    .tabItem { Label("連線", systemImage: "point.3.connected.trianglepath.dotted") }
            }
        }
    }
}
