package expo.modules.wechatpaymodule

import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

class WechatPayModule : Module() {

    override fun definition() = ModuleDefinition {
        Name("WechatPayModule")

        Events("onPaymentResult", "onFinalConfirm")

        AsyncFunction("isWechatInstalled") {
            // TODO: 检查是否安装微信
            false
        }

        Function("init") { appId: String ->
            // TODO: 初始化微信支付
            println("WechatPayModule init with appId: $appId")
        }

        AsyncFunction("pay") { _: Map<String, Any> ->
            throw IllegalStateException("WeChat Pay SDK is not integrated on Android")
        }

        Function("emitFinalConfirmEvent") { message: String ->
            sendEvent("onFinalConfirm", mapOf(
                "message" to message,
                "timestamp" to System.currentTimeMillis()
            ))
        }
    }
}
