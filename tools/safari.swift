// Opens the game in the WebKit engine that comes with the Mac (the same engine as Safari, and the one iPhones use), in the background, with nothing to download.
//   swiftc -O -o /tmp/safari tools/safari.swift
//   /tmp/safari "http://localhost:5210/?phone=1" 844 390 30 script.js output_folder
// After the address: width, height, seconds to wait for the game to open, then a JS file to run in the page. If the JS returns an object it is printed;
// any key holding a "data:image/jpeg;base64,..." string is saved as a picture. To photograph text and buttons too, split the script with lines "//--- name".
import Cocoa
import WebKit
setvbuf(stdout, nil, _IONBF, 0)
let A = CommandLine.arguments, W = Double(A[2])!, H = Double(A[3])!, wait = Double(A[4])!, script = try! String(contentsOfFile: A[5], encoding: .utf8), out = A[6], phone = A.count > 7
class D: NSObject, NSApplicationDelegate, WKScriptMessageHandler, WKNavigationDelegate {
  var w: NSWindow!, v: WKWebView!
  func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage) { print("[page]", m.body) }
  func webView(_ v: WKWebView, didFail n: WKNavigation!, withError e: Error) { print("ERROR opening the page", e) }
  func webView(_ v: WKWebView, didFailProvisionalNavigation n: WKNavigation!, withError e: Error) { print("ERROR opening the page", e); exit(1) }
  func webViewWebContentProcessDidTerminate(_ v: WKWebView) { print("ERROR: the system shut the page down (out of memory, or it crashed)"); exit(1) }
  var act: Any?
  @MainActor func snap(_ p: String) async { let c = WKSnapshotConfiguration(); c.afterScreenUpdates = true; if let im = try? await v.takeSnapshot(configuration: c), let t = im.tiffRepresentation, let b = NSBitmapImageRep(data: t), let j = b.representation(using: .jpeg, properties: [.compressionFactor: 0.9]) { try? j.write(to: URL(fileURLWithPath: p)); print("picture of the page", p) } else { print("could NOT photograph the page") } }
  func applicationDidFinishLaunching(_ n: Notification) {
    act = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical], reason: "testing the game")
    let c = WKWebViewConfiguration(); c.websiteDataStore = .nonPersistent(); c.mediaTypesRequiringUserActionForPlayback = []
    let js = "{const P=x=>webkit.messageHandlers.log.postMessage(String(x).slice(0,900));for(const k of ['warn','error']){const o=console[k];console[k]=(...a)=>{P(k+' '+a.map(x=>x&&x.stack||String(x)).join(' '));o.apply(console,a)}}addEventListener('error',e=>P('ERROR '+e.message+' '+e.filename+':'+e.lineno));addEventListener('unhandledrejection',e=>P('ERROR in a promise '+(e.reason&&(e.reason.stack||e.reason))))}"
    c.userContentController.addUserScript(WKUserScript(source: js, injectionTime: .atDocumentStart, forMainFrameOnly: false)); c.userContentController.add(self, name: "log")
    v = WKWebView(frame: NSRect(x: 0, y: 0, width: W, height: H), configuration: c); v.navigationDelegate = self
    if phone { v.customUserAgent = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.5 Mobile/15E148 Safari/604.1" }
    let s = NSSelectorFromString("_setWindowOcclusionDetectionEnabled:"); if v.responds(to: s) { typealias F = @convention(c) (AnyObject, Selector, Bool) -> Void; unsafeBitCast(v.method(for: s), to: F.self)(v, s, false) } // a window outside the screen still draws
    w = NSWindow(contentRect: NSRect(x: -9000, y: 0, width: W, height: H), styleMask: [.borderless], backing: .buffered, defer: false); w.contentView = v; w.orderBack(nil); v.load(URLRequest(url: URL(string: A[1])!))
    DispatchQueue.main.asyncAfter(deadline: .now() + wait) { Task { @MainActor in
      // several scenes: parts separated by a line //--- name ; after each part the whole page is photographed
      if script.contains("//--- ") { for part in script.components(separatedBy: "//--- ").dropFirst() { let i = part.firstIndex(of: "\n")!, name = String(part[..<i]).trimmingCharacters(in: .whitespaces), body = String(part[i...]); do { let r = try await self.v.callAsyncJavaScript(body, arguments: [:], in: nil, contentWorld: .page); if let r = r { print(name, r) } } catch { print("ERROR", name, error) }; try? await Task.sleep(nanoseconds: 700_000_000); await self.snap("\(out)/\(name).jpg") }; exit(0) }
      do { let r = try await self.v.callAsyncJavaScript(script, arguments: [:], in: nil, contentWorld: .page); if let d = r as? [String: Any] { for (k, x) in d.sorted(by: { $0.key < $1.key }) { if let s = x as? String, s.hasPrefix("data:image"), let b = Data(base64Encoded: String(s.split(separator: ",")[1])) { let p = "\(out)/\(k).jpg"; try b.write(to: URL(fileURLWithPath: p)); print("picture", p) } else { print(k, x) } } } else { print(r ?? "nothing") } } catch { print("ERROR in the script", error) }
      exit(0) } }
  }
}
let app = NSApplication.shared, d = D(); app.delegate = d; app.setActivationPolicy(.accessory); app.run()
