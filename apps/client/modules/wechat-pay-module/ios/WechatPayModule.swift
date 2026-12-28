import ExpoModulesCore

public class WechatPayModule: Module {
  private var appId: String = ""

  public func definition() -> ModuleDefinition {
    Name("WechatPayModule")

    Events("onFinalConfirm")

    Function("init") { (appId: String) in
      self.appId = appId
    }

    AsyncFunction("isWechatInstalled") { () -> Bool in
      return false
    }

    AsyncFunction("pay") { (_: [String: Any]) in
      throw NSError(
        domain: "WechatPayModule",
        code: 1,
        userInfo: [NSLocalizedDescriptionKey: "WeChat Pay SDK is not integrated on iOS"]
      )
    }

    Function("emitFinalConfirmEvent") { (message: String) in
      self.sendEvent("onFinalConfirm", ["message": message])
    }
  }
}
