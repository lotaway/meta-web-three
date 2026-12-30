# WeChat Pay Module

Expo native module for WeChat installation detection and payment.

## Platform status

| Platform | App detection | Payment |
|----------|---------------|---------|
| iOS | Supported | Native request and callback code added; build/device verification pending |
| Android | Supported | Native request/callback code added; backend integration and build/device verification pending |
| Web | Not supported | Not supported |

## Android integration

The module uses the pinned `com.tencent.mm.opensdk:wechat-sdk-android:6.8.0` dependency. The `with-payment` config plugin registers the app callback activity at the required application package path, configures its `singleTask` launch mode, and injects the configured WeChat App ID. The native request/callback path is implemented, but end-to-end payment is unavailable because the server's WeChat unified-order parameter generation and payment verification are still intentionally unimplemented.

Call `init` before `pay`. The payment promise resolves only after the native `WXPayEntryActivity` receives a successful WeChat payment response. A user cancellation rejects with code `USER_CANCEL`; other WeChat response codes reject with their numeric code. A successful client callback is not proof of settlement; the backend payment notification or order-query result remains authoritative.

## iOS integration

The iOS OpenSDK framework is staged with `scripts/download-sdks.js`. The module registers `WXApi`, sends `PayReq`, and receives URL/Universal Link callbacks through an Expo AppDelegate subscriber. Set both `EXPO_PUBLIC_WECHAT_APP_ID` and `EXPO_PUBLIC_WECHAT_UNIVERSAL_LINK`; the config plugin registers the URL scheme and the Universal Link associated domain. The Universal Link must also be configured for the app in the WeChat Open Platform console.

## Usage

```typescript
import WechatPayModule from 'wechat-pay-module'

const installed = await WechatPayModule.isWechatInstalled()

WechatPayModule.init(process.env.EXPO_PUBLIC_WECHAT_APP_ID ?? '')

await WechatPayModule.pay({
  partnerId: 'merchant-id',
  prepayId: 'prepay-id',
  nonceStr: 'nonce',
  timeStamp: 'timestamp',
  packageValue: 'Sign=WXPay',
  sign: 'signature'
})
```

Set `EXPO_PUBLIC_WECHAT_APP_ID` and `EXPO_PUBLIC_WECHAT_UNIVERSAL_LINK` when building the app. The app ID configures the native SDK and callback URL scheme; the Universal Link is required by the iOS SDK and its associated domain entitlement.

## Verification status

Android Gradle compilation, iOS CocoaPods/Xcode compilation, and real-device payment callbacks have not been executed in the current environment. The server-side WeChat payment flow is also not implemented. Do not treat this module as production-verified.

## License

MIT
