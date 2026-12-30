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
        private var pendingPaymentPromise: Promise? = null

        @JvmStatic
        fun dispatchPaymentResult(errCode: Int, errStr: String?) {
            val promise = synchronized(this) {
                pendingPaymentPromise.also { pendingPaymentPromise = null }
            } ?: return
            when (errCode) {
                0 -> promise.resolve(null)
                -2 -> promise.reject("USER_CANCEL", errStr ?: "WeChat payment was cancelled", null)
                else -> promise.reject(
                    errCode.toString(),
                    errStr ?: "WeChat payment failed",
                    null
                )
            }
        }

        private fun registerPaymentPromise(promise: Promise): Boolean = synchronized(this) {
            if (pendingPaymentPromise != null) return@synchronized false
            pendingPaymentPromise = promise
            true
        }

        private fun rejectPendingPayment(code: String, message: String, cause: Throwable? = null) {
            val promise = synchronized(this) {
                pendingPaymentPromise.also { pendingPaymentPromise = null }
            }
            promise?.reject(code, message, cause)
        }
    }

    override fun definition() = ModuleDefinition {
        Name("WechatPayModule")

        Events("onFinalConfirm")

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
            val applicationInfo = context.packageManager.getApplicationInfo(
                context.packageName,
                PackageManager.GET_META_DATA
            )
            val configuredAppId = applicationInfo.metaData?.getString("com.metawebthree.wechat.APP_ID")
            require(configuredAppId == appId) { "WeChat App ID does not match the native build configuration" }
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
            if (!registerPaymentPromise(promise)) {
                promise.reject("PAYMENT_IN_PROGRESS", "Another WeChat payment is already in progress", null)
                return@AsyncFunction
            }
            Thread {
                try {
                    if (!api.sendReq(request)) {
                        rejectPendingPayment("SEND_REQUEST_FAILED", "WeChat rejected the payment request")
                    }
                } catch (exception: Exception) {
                    rejectPendingPayment(
                        "SEND_REQUEST_FAILED",
                        exception.message ?: "Failed to send WeChat payment request",
                        exception
                    )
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
