import ExpoModulesCore
import UIKit
import WechatOpenSDK

public final class WechatPayCoordinator: NSObject, WXApiDelegate {
  public static let shared = WechatPayCoordinator()

  private var pendingPromise: Promise?

  public func send(_ request: PayReq, promise: Promise) {
    DispatchQueue.main.async {
      guard self.pendingPromise == nil else {
        promise.reject("PAYMENT_IN_PROGRESS", "Another WeChat payment is already in progress")
        return
      }
      self.pendingPromise = promise
      WXApi.send(request) { success in
        guard !success, self.pendingPromise != nil else {
          return
        }
        self.pendingPromise = nil
        promise.reject("SEND_REQUEST_FAILED", "WeChat rejected the payment request")
      }
    }
  }

  public func onReq(_ request: BaseReq) {
  }

  public func onResp(_ response: BaseResp) {
    guard response is PayResp, let promise = pendingPromise else {
      return
    }
    pendingPromise = nil
    switch response.errCode {
    case 0:
      promise.resolve(nil)
    case -2:
      promise.reject("USER_CANCEL", response.errStr ?? "WeChat payment was cancelled")
    default:
      promise.reject(
        String(response.errCode),
        response.errStr ?? "WeChat payment failed"
      )
    }
  }
}

public class WechatPayModule: Module {
  private var appId: String?

  public func definition() -> ModuleDefinition {
    Name("WechatPayModule")

    Events("onFinalConfirm")

    Function("init") { (appId: String) in
      guard !appId.isEmpty else {
        throw NSError(
          domain: "WechatPayModule",
          code: 1,
          userInfo: [NSLocalizedDescriptionKey: "WeChat appId is required"]
        )
      }
      guard let configuredAppId = Bundle.main.object(forInfoDictionaryKey: "WeChatAppId") as? String,
            configuredAppId == appId else {
        throw NSError(
          domain: "WechatPayModule",
          code: 4,
          userInfo: [NSLocalizedDescriptionKey: "WeChat App ID does not match the native build configuration"]
        )
      }
      guard let universalLink = Bundle.main.object(forInfoDictionaryKey: "WeChatUniversalLink") as? String,
            let url = URL(string: universalLink),
            url.scheme == "https",
            url.host != nil else {
        throw NSError(
          domain: "WechatPayModule",
          code: 2,
          userInfo: [NSLocalizedDescriptionKey: "A valid WeChat Universal Link is required on iOS"]
        )
      }
      let register = {
        WXApi.registerApp(appId, universalLink: universalLink)
      }
      let registered = Thread.isMainThread ? register() : DispatchQueue.main.sync(execute: register)
      guard registered else {
        throw NSError(
          domain: "WechatPayModule",
          code: 3,
          userInfo: [NSLocalizedDescriptionKey: "Failed to register WeChat appId"]
        )
      }
      self.appId = appId
    }

    AsyncFunction("isWechatInstalled") { () -> Bool in
      WXApi.isWXAppInstalled()
    }

    AsyncFunction("pay") { (params: [String: Any], promise: Promise) in
      guard let appId = self.appId else {
        promise.reject("APP_ID_MISSING", "WeChat Pay is not initialized")
        return
      }
      let requiredFields = ["partnerId", "prepayId", "nonceStr", "timeStamp", "packageValue", "sign"]
      var values: [String: String] = [:]
      for field in requiredFields {
        guard let value = params[field] as? String, !value.isEmpty else {
          promise.reject("INVALID_PAYMENT_PARAMS", "\(field) is required")
          return
        }
        values[field] = value
      }
      guard let timestamp = UInt32(values["timeStamp"] ?? "") else {
        promise.reject("INVALID_PAYMENT_PARAMS", "timeStamp must be a valid unsigned 32-bit integer")
        return
      }
      let request = PayReq()
      request.partnerId = values["partnerId"]!
      request.prepayId = values["prepayId"]!
      request.nonceStr = values["nonceStr"]!
      request.timeStamp = timestamp
      request.package = values["packageValue"]!
      request.sign = values["sign"]!
      WechatPayCoordinator.shared.send(request, promise: promise)
    }

    Function("emitFinalConfirmEvent") { (message: String) in
      self.sendEvent("onFinalConfirm", [
        "message": message,
        "timestamp": Int64(Date().timeIntervalSince1970 * 1000)
      ])
    }
  }
}

public class WechatPayAppDelegateSubscriber: ExpoAppDelegateSubscriber {
  public func application(
    _ application: UIApplication,
    didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil
  ) -> Bool {
    guard let appId = Bundle.main.object(forInfoDictionaryKey: "WeChatAppId") as? String,
          let universalLink = Bundle.main.object(forInfoDictionaryKey: "WeChatUniversalLink") as? String else {
      return true
    }
    WXApi.registerApp(appId, universalLink: universalLink)
    return true
  }

  public func application(
    _ application: UIApplication,
    open url: URL,
    options: [UIApplication.OpenURLOptionsKey: Any] = [:]
  ) -> Bool {
    WXApi.handleOpen(url, delegate: WechatPayCoordinator.shared)
  }

  public func application(
    _ application: UIApplication,
    continue userActivity: NSUserActivity,
    restorationHandler: @escaping ([UIUserActivityRestoring]?) -> Void
  ) -> Bool {
    WXApi.handleOpenUniversalLink(userActivity, delegate: WechatPayCoordinator.shared)
  }
}
