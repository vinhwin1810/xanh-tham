// Mở game bằng lõi WebKit có sẵn trong máy Mac (chính là lõi của Safari, iPhone cũng dùng lõi này), chạy ngầm, không cần tải gì.
//   swiftc -O -o /tmp/safari tools/safari.swift
//   /tmp/safari "http://localhost:5210/?phone=1" 844 390 30 kịch_bản.js thư_mục_ra
// Bốn số sau địa chỉ: rộng, cao, số giây chờ game mở xong, rồi tới file JS chạy trong trang. JS trả về một object thì in ra;
// khoá nào là chuỗi "data:image/jpeg;base64,…" thì lưu thành ảnh. Muốn chụp cả chữ và nút: chia kịch bản bằng các dòng "//--- tên".
import Cocoa
import WebKit
setvbuf(stdout, nil, _IONBF, 0)
let A = CommandLine.arguments, W = Double(A[2])!, H = Double(A[3])!, wait = Double(A[4])!, script = try! String(contentsOfFile: A[5], encoding: .utf8), out = A[6], phone = A.count > 7
class D: NSObject, NSApplicationDelegate, WKScriptMessageHandler, WKNavigationDelegate {
  var w: NSWindow!, v: WKWebView!
  func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage) { print("[trang]", m.body) }
  func webView(_ v: WKWebView, didFail n: WKNavigation!, withError e: Error) { print("LỖI mở trang", e) }
  func webView(_ v: WKWebView, didFailProvisionalNavigation n: WKNavigation!, withError e: Error) { print("LỖI mở trang", e); exit(1) }
  func webViewWebContentProcessDidTerminate(_ v: WKWebView) { print("LỖI: trang bị hệ thống tắt (hết bộ nhớ hoặc sập)"); exit(1) }
  var act: Any?
  @MainActor func chup(_ p: String) async { let c = WKSnapshotConfiguration(); c.afterScreenUpdates = true; if let im = try? await v.takeSnapshot(configuration: c), let t = im.tiffRepresentation, let b = NSBitmapImageRep(data: t), let j = b.representation(using: .jpeg, properties: [.compressionFactor: 0.9]) { try? j.write(to: URL(fileURLWithPath: p)); print("chụp trang", p) } else { print("KHÔNG chụp được trang") } }
  func applicationDidFinishLaunching(_ n: Notification) {
    act = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical], reason: "thử game")
    let c = WKWebViewConfiguration(); c.websiteDataStore = .nonPersistent(); c.mediaTypesRequiringUserActionForPlayback = []
    let js = "{const P=x=>webkit.messageHandlers.log.postMessage(String(x).slice(0,900));for(const k of ['warn','error']){const o=console[k];console[k]=(...a)=>{P(k+' '+a.map(x=>x&&x.stack||String(x)).join(' '));o.apply(console,a)}}addEventListener('error',e=>P('LỖI '+e.message+' '+e.filename+':'+e.lineno));addEventListener('unhandledrejection',e=>P('LỖI hứa '+(e.reason&&(e.reason.stack||e.reason))))}"
    c.userContentController.addUserScript(WKUserScript(source: js, injectionTime: .atDocumentStart, forMainFrameOnly: false)); c.userContentController.add(self, name: "log")
    v = WKWebView(frame: NSRect(x: 0, y: 0, width: W, height: H), configuration: c); v.navigationDelegate = self
    if phone { v.customUserAgent = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.5 Mobile/15E148 Safari/604.1" }
    let s = NSSelectorFromString("_setWindowOcclusionDetectionEnabled:"); if v.responds(to: s) { typealias F = @convention(c) (AnyObject, Selector, Bool) -> Void; unsafeBitCast(v.method(for: s), to: F.self)(v, s, false) } // cửa sổ nằm ngoài màn hình vẫn vẽ
    w = NSWindow(contentRect: NSRect(x: -9000, y: 0, width: W, height: H), styleMask: [.borderless], backing: .buffered, defer: false); w.contentView = v; w.orderBack(nil); v.load(URLRequest(url: URL(string: A[1])!))
    DispatchQueue.main.asyncAfter(deadline: .now() + wait) { Task { @MainActor in
      // nhiều cảnh: các đoạn cách nhau bằng dòng //--- tên ; mỗi đoạn chạy xong thì chụp cả trang
      if script.contains("//--- ") { for part in script.components(separatedBy: "//--- ").dropFirst() { let i = part.firstIndex(of: "\n")!, name = String(part[..<i]).trimmingCharacters(in: .whitespaces), body = String(part[i...]); do { let r = try await self.v.callAsyncJavaScript(body, arguments: [:], in: nil, contentWorld: .page); if let r = r { print(name, r) } } catch { print("LỖI", name, error) }; try? await Task.sleep(nanoseconds: 700_000_000); await self.chup("\(out)/\(name).jpg") }; exit(0) }
      do { let r = try await self.v.callAsyncJavaScript(script, arguments: [:], in: nil, contentWorld: .page); if let d = r as? [String: Any] { for (k, x) in d.sorted(by: { $0.key < $1.key }) { if let s = x as? String, s.hasPrefix("data:image"), let b = Data(base64Encoded: String(s.split(separator: ",")[1])) { let p = "\(out)/\(k).jpg"; try b.write(to: URL(fileURLWithPath: p)); print("ảnh", p) } else { print(k, x) } } } else { print(r ?? "không có gì") } } catch { print("LỖI kịch bản", error) }
      exit(0) } }
  }
}
let app = NSApplication.shared, d = D(); app.delegate = d; app.setActivationPolicy(.accessory); app.run()
