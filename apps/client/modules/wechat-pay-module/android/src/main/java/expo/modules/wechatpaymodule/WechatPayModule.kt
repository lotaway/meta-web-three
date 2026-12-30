package expo.modules.wechatpaymodule

import android.content.pm.PackageManager
import com.tencent.mm.opensdk.modelpay.PayReq
import com.tencent.mm.opensdk.openapi.IWXAPI
import com.tencent.mm.opensdk.openapi.WXAPIFactory
import expo.modules.kotlin.Promise
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

class WechatPayModule : Module() {

    private var appId: String? = null
    private var wxApi: IWXAPI? = null

    companion object {
        @Volatile
        private var paymentResultHandler: ((Int, String?) -> Unit)? = null

        @JvmStatic
        fun dispatchPaymentResult(errCode: Int, errStr: String?) {
            paymentResultHandler?.invoke(errCode, errStr)
        }
    }

    override fun definition() = ModuleDefinition {
        Name("WechatPayModule")

        Events("onFinalConfirm", "onPaymentResult")

        paymentResultHandler = { errCode, errStr ->
            sendEvent("onPaymentResult", mapOf("errCode" to errCode, "errStr" to errStr))
        }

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

        Function("init") { appId: String ->
            require(appId.isNotBlank()) { "WeChat appId is required" }
            val context = requireNotNull(appContext.reactContext) { "React context is unavailable" }
            val api = WXAPIFactory.createWXAPI(context, appId, false)
            require(api.registerApp(appId)) { "Failed to register WeChat appId" }
            this@WechatPayModule.appId = appId
            this@WechatPayModule.wxApi = api
        }

        AsyncFunction("pay") { promise: Promise, params: Map<String, Any> ->
            val currentAppId = appId
            val api = wxApi
            if (currentAppId.isNullOrBlank() || api == null) {
                promise.reject("APP_ID_MISSING", "WeChat Pay is not initialized", null)
                return@AsyncFunction
            }
            val request = createPayRequest(currentAppId, params, promise) ?: return@AsyncFunction
            Thread {
                try {
                    if (api.sendReq(request)) {
                        promise.resolve(null)
                    } else {
                        promise.reject("SEND_REQUEST_FAILED", "WeChat rejected the payment request", null)
                    }
                } catch (exception: Exception) {
                    promise.reject("SEND_REQUEST_FAILED", exception.message ?: "Failed to send WeChat payment request", exception)
                }
            }.start()
        }

        Function("emitFinalConfirmEvent") { message: String ->
            sendEvent("onFinalConfirm", mapOf(
                "message" to message,
                "timestamp" to System.currentTimeMillis()
            ))
        }
    }

    private fun createPayRequest(
        appId: String,
        params: Map<String, Any>,
        promise: Promise
    ): PayReq? {
        val fields = listOf("partnerId", "prepayId", "nonceStr", "timeStamp", "packageValue", "sign")
        val values = fields.associateWith { params[it] as? String }
        val missing = fields.firstOrNull { values[it].isNullOrBlank() }
        if (missing != null) {
            promise.reject("INVALID_PAYMENT_PARAMS", "$missing is required", null)
            return null
        }
        return PayReq().apply {
            this.appId = appId
            partnerId = values.getValue("partnerId")!!
            prepayId = values.getValue("prepayId")!!
            nonceStr = values.getValue("nonceStr")!!
            timeStamp = values.getValue("timeStamp")!!
            packageValue = values.getValue("packageValue")!!
            sign = values.getValue("sign")!!
        }
    }
}
