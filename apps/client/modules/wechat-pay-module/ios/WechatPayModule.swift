import ExpoModulesCore
import UIKit

public class WechatPayModule: Module {
  public func definition() -> ModuleDefinition {
    Name("WechatPayModule")

    Events("onFinalConfirm")

    Function("init") { (_: String) in
      throw NSError(
        domain: "WechatPayModule",
        code: 1,
        userInfo: [NSLocalizedDescriptionKey: "WeChat Pay SDK is not integrated on iOS"]
      )
    }

    AsyncFunction("isWechatInstalled") { () -> Bool in
      guard let url = URL(string: "weixin://") else {
        return false
      }
      return UIApplication.shared.canOpenURL(url)
    }

    AsyncFunction("pay") { (_: [String: Any]) in
      throw NSError(
        domain: "WechatPayModule",
        code: 1,
        userInfo: [NSLocalizedDescriptionKey: "WeChat Pay SDK is not integrated on iOS"]
      )
    }

    Function("emitFinalConfirmEvent") { (message: String) in
      self.sendEvent("onFinalConfirm", [
        "message": message,
        "timestamp": Int64(Date().timeIntervalSince1970 * 1000)
      ])
    }
  }
}
