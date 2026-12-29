package expo.modules.wechatpaymodule

import android.content.pm.PackageManager
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

class WechatPayModule : Module() {

    override fun definition() = ModuleDefinition {
        Name("WechatPayModule")

        Events("onPaymentResult", "onFinalConfirm")

        AsyncFunction("isWechatInstalled") {
            val packageManager = appContext.reactContext?.packageManager
            if (packageManager == null) {
                false
            } else {
                try {
                    packageManager.getPackageInfo("com.tencent.mm", 0)
                    true
                } catch (_: PackageManager.NameNotFoundException) {
                    false
                }
            }
        }

        Function("init") { _: String ->
            throw IllegalStateException("WeChat Pay SDK is not integrated on Android")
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
