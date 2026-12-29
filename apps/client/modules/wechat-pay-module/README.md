# WeChat Pay Module

Expo native module for WeChat installation detection and payment integration.

## Current status

- Android and iOS can detect whether the WeChat app is installed.
- Payment is not available yet because the WeChat Pay SDK and native payment callback flow are not integrated.
- Calling `init` or `pay` reports an explicit unsupported-platform error instead of reporting a false successful initialization.

## Installation

```bash
expo install wechat-pay-module
```

## Usage

```typescript
import WechatPayModule from 'wechat-pay-module'

const installed = await WechatPayModule.isWechatInstalled()
```

Set `EXPO_PUBLIC_WECHAT_APP_ID` when building the app so the config plugin can register the WeChat callback URL scheme and iOS URL query schemes.

## Platform status

| Platform | App detection | Payment |
|----------|---------------|---------|
| iOS | Supported | Not integrated |
| Android | Supported | Not integrated |
| Web | Not supported | Not supported |

## License

MIT
