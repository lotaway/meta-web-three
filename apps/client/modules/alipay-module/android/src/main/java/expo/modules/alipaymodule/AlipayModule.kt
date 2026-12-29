package expo.modules.alipaymodule

import android.app.Activity
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import expo.modules.kotlin.Promise
import com.alipay.sdk.app.PayTask

class AlipayModule : Module() {

    private var appId: String? = null

    override fun definition() = ModuleDefinition {
        Name("AlipayModule")

        Function("init") { appId: String ->
            require(appId.isNotBlank()) { "Alipay appId is required" }
            this@AlipayModule.appId = appId
        }

        AsyncFunction("pay") { promise: Promise, params: Map<String, Any> ->
            val orderString = params["orderString"] as? String
            if (orderString.isNullOrBlank()) {
                promise.reject("INVALID_ORDER", "orderString is required", null)
                return@AsyncFunction
            }
            if (appId.isNullOrBlank()) {
                promise.reject("APP_ID_MISSING", "Alipay appId is not initialized", null)
                return@AsyncFunction
            }
            val activity = appContext.currentActivity
            if (activity == null || activity.isFinishing) {
                promise.reject("ACTIVITY_UNAVAILABLE", "A foreground Activity is required for Alipay", null)
                return@AsyncFunction
            }
            executePayment(activity, orderString, promise)
        }
    }

    private fun executePayment(activity: Activity, orderString: String, promise: Promise) {
        Thread {
            try {
                val result = PayTask(activity).payV2(orderString, true)
                val status = result["resultStatus"]
                val message = result["memo"] ?: "Alipay payment failed"
                activity.runOnUiThread {
                    when (status) {
                        "9000" -> promise.resolve(result["result"] ?: "")
                        "6001" -> promise.reject("6001", "User canceled", null)
                        "8000" -> promise.reject("8000", "Alipay payment is still processing", null)
                        else -> promise.reject(status ?: "PAYMENT_FAILED", message, null)
                    }
                }
            } catch (exception: Exception) {
                activity.runOnUiThread {
                    promise.reject("PAYMENT_FAILED", exception.message ?: "Alipay payment failed", exception)
                }
            }
        }.start()
    }
}
