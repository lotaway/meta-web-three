package expo.modules.alipaymodule

import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import expo.modules.kotlin.Promise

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
            if (orderString.isNullOrEmpty()) {
                promise.reject("INVALID_PARAM", "orderString is required", null)
                return@AsyncFunction
            }
            if (appId.isNullOrBlank()) {
                promise.reject("APP_ID_MISSING", "Alipay appId is not initialized", null)
                return@AsyncFunction
            }
            promise.reject("SDK_NOT_INTEGRATED", "Alipay SDK is not integrated on Android", null)
        }
    }
}
