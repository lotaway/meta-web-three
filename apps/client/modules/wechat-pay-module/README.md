# WeChat Pay Module

Expo native module for WeChat installation detection and payment.

## Platform status

| Platform | App detection | Payment |
|----------|---------------|---------|
| iOS | Supported | Not integrated |
| Android | Supported | Native request/callback code added; backend integration and build/device verification pending |
| Web | Not supported | Not supported |

## Android integration

The module uses the pinned `com.tencent.mm.opensdk:wechat-sdk-android:6.8.0` dependency. The `with-payment` config plugin registers the app callback activity at the required application package path, configures its `singleTask` launch mode, and injects the configured WeChat App ID. The native request/callback path is implemented, but end-to-end payment is unavailable because the server's WeChat unified-order parameter generation and payment verification are still intentionally unimplemented.

Call `init` before `pay`. The payment promise resolves only after the native `WXPayEntryActivity` receives a successful WeChat payment response. A user cancellation rejects with code `USER_CANCEL`; other WeChat response codes reject with their numeric code. A successful client callback is not proof of settlement; the backend payment notification or order-query result remains authoritative.

## iOS integration

The iOS OpenSDK framework can be staged with `scripts/download-sdks.js`, but `WXApi` registration, payment request dispatch, URL callback handling, and response forwarding are not implemented yet.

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

Set `EXPO_PUBLIC_WECHAT_APP_ID` when building the app so the config plugin can register the callback URL scheme and native Android callback activity.

## Verification status

Android Gradle compilation, iOS CocoaPods/Xcode compilation, and real-device payment callbacks have not been executed in the current environment. The server-side WeChat payment flow is also not implemented. Do not treat this module as production-verified.

## License

MIT
