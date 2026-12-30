# WeChat Pay Module

Expo native module for WeChat installation detection and payment.

## Platform status

| Platform | App detection | Payment |
|----------|---------------|---------|
| iOS | Supported | Native request and callback code added; build/device verification pending |
| Android | Supported | Native request/callback implemented; server API v3 integrated; build/device verification pending |
| Web | Not supported | Not supported |

## Android integration

The module uses the pinned `com.tencent.mm.opensdk:wechat-sdk-android:6.8.0` dependency. The `with-payment` config plugin registers the app callback activity at the required application package path, configures its `singleTask` launch mode, and injects the configured WeChat App ID. The server uses `wechatpay-java:0.2.17` for App Pay prepay, notification verification/decryption, and order-number queries. End-to-end payment remains disabled by default and requires merchant credentials, a mounted merchant private key, a public HTTPS notification URL, and successful build/device verification.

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

Android Gradle compilation, iOS CocoaPods/Xcode compilation, mall-trade-service Maven compilation/tests, and real-device payment callbacks have not been executed. Do not treat this module as production-verified.

## License

MIT
