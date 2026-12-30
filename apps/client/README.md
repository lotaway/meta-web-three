# Welcome to your Expo app 👋

This is an [Expo](https://expo.dev) project created with [`create-expo-app`](https://www.npmjs.com/package/create-expo-app).

## Get started

1. Install dependencies

   ```bash
   npm install
   ```

2. Start the app

   ```bash
   npx expo start
   ```

In the output, you'll find options to open the app in a

- [development build](https://docs.expo.dev/develop/development-builds/introduction/)
- [Android emulator](https://docs.expo.dev/workflow/android-studio-emulator/)
- [iOS simulator](https://docs.expo.dev/workflow/ios-simulator/)
- [Expo Go](https://expo.dev/go), a limited sandbox for trying out app development with Expo

You can start developing by editing the files inside the **app** directory. This project uses [file-based routing](https://docs.expo.dev/router/introduction).

### Local development environment variables

After copying `.env.example` to `.env`, only **one variable matters** for local development:

- `EXPO_PUBLIC_BACK_API_HOST` — backend gateway address on the RN side. Metro only inlines `EXPO_PUBLIC_*` (`NEXT_PUBLIC_*` only applies to the web).
  - When left empty, it is derived automatically from the Expo dev server `hostUri`: iOS simulator falls back to `localhost`, Android emulator falls back to `10.0.2.2`.
  - Android emulator: explicitly set `EXPO_PUBLIC_BACK_API_HOST=http://10.0.2.2:10081`
  - Physical device: use the dev machine's LAN IP, e.g. `EXPO_PUBLIC_BACK_API_HOST=http://192.168.1.110:10081`

All other variables can be left unset for local development:

- `NEXT_PUBLIC_BACK_API_DOC_HOST` / `NEXT_PUBLIC_BACK_API_HOST`: used only by the web / code generation workflow.
- `EXPO_PUBLIC_PASSKEY_ENABLED` (default false) and `EXPO_PUBLIC_PASSKEY_RP_ID` (default `localhost`): defaults are already provided in code.
- `EXPO_PUBLIC_WECHAT_APP_ID` / `EXPO_PUBLIC_WECHAT_UNIVERSAL_LINK` / `EXPO_PUBLIC_ALIPAY_APP_ID` / `EXPO_PUBLIC_STRIPE_PUBLISHABLE_KEY`: payment-related only; WeChat iOS requires both the App ID and an HTTPS Universal Link.
- `BACKEND_API_ROOT_DIR` / `CONTRACT_ROOT_DIR`: needed only by the `generate:enum` / `generate:contract:abi` scripts.

## Get a fresh project

When you're ready, run:

```bash
npm run reset-project
```

This command will move the starter code to the **app-example** directory and create a blank **app** directory where you can start developing.

## Learn more

To learn more about developing your project with Expo, look at the following resources:

- [Expo documentation](https://docs.expo.dev/): Learn fundamentals, or go into advanced topics with our [guides](https://docs.expo.dev/guides).
- [Learn Expo tutorial](https://docs.expo.dev/tutorial/introduction/): Follow a step-by-step tutorial where you'll create a project that runs on Android, iOS, and the web.

## Join the community

Join our community of developers creating universal apps.

- [Expo on GitHub](https://github.com/expo/expo): View our open source platform and contribute.
- [Discord community](https://chat.expo.dev): Chat with Expo users and ask questions.

## ios module generate

If want to edit ios directory or ios turbo module code, need to use `npm run pod` in project root or use `pod install` inside ios directory to link, generate relative libs and framework, base code.

## Get the iOS device UDID for previewing the app

[https://www.betaqr.com.cn/udid](https://www.betaqr.com.cn/udid)

## Release

### iOS certificates and provisioning profiles

Expo EAS manages certificates and provisioning profiles automatically through the Apple Developer API, so there is no need to download/configure them manually. Here is how it works:

When you run `eas build:configure` or run `eas build --platform ios` for the first time, the Expo CLI will ask you to:

- Sign in with an Apple Developer account (requires Account Holder or Admin permissions).
- Enable App Store Connect API access (an API Key must be generated in Apple Developer).
- Authorize Expo to use your team ID (`appleTeamId`).

The EAS servers then perform the following automatically through the Apple API:

- Create the required Development/Distribution Certificates
- Generate matching Provisioning Profiles
- Handle push certificates (partially manual, see below)
- Set the `EXPO_APPLE_PASSWORD` and `EXPO_APPLE_APP_SPECIFIC_PASSWORD` environment variables for CI automation

### How to generate an APK

Android builds default to the `yarn deploy:android` command, which produces a Google AAB file. If you need an APK, there are two options:
Option 1 — change the build method in `eas.json` and rebuild:

```json
"build": {
    "android": {
      "buildType": "apk",
      "gradleCommand": ":app:assembleRelease"
    }
  }
```

Option 2 — use a conversion tool. Install and configure [bundletool](https://github.com/google/bundletool), then run:

```bash
bundletool build-apks --bundle=build.aab --output=app.apks --mode=universal --ks=./keys/android.jks --ks-key-alias=android-keys --ks-pass=pass:your-keystore-password --key-pass=pass:your-key-password
```

The output is a Google `apks` file containing multiple files; unzip it to get the APK:

```bash
unzip app.apks
```

You can also install the APKS directly to a local device:

```bash
bundletool install-apks --apks=app.apks
```

## Code generation

### Generate API Interfaces

This method relies on the OpenAPI interface documentation and generator. The shared script is located at `apps/tools/OpenApiToTS.js`, used by both `apps/client/` and `apps/backstage-admin/`.

**Workflow:** Download OpenAPI docs → Generate TypeScript-Fetch API client → Inject env variable as base URL.

**Prerequisites:**
- Backend service is running
- Install openapi-generator-cli: `npm install -g @openapitools/openapi-generator-cli`

**Configuration (`.env`, `.env.development` or `.env.local`):**
```bash
NEXT_PUBLIC_BACK_API_HOST=http://localhost:10081
NEXT_PUBLIC_BACK_API_DOC_HOST=http://localhost:10081   # defaults to API_HOST
```

> 生成脚本按 `.env` → `.env.development` → `.env.local` 的顺序加载，
> 端口统一取网关的 10081（见 `scripts/server-services-registry.sh`），不要在代码里写死。

**Run:**
```bash
yarn generate:api
```

**Generated structure:**
```
src/generated/api/
├── apis/           # API classes (one per Controller)
├── models/         # TypeScript interfaces / type definitions
├── runtime.ts      # Base runtime
├── index.ts        # Export entry
└── openapi.json    # Raw OpenAPI spec
```

**Usage:**
```typescript
import { DefaultApi, OrderApi } from '@/generated/api'

const api = new DefaultApi()
const orders = await api.listOrders({ status: 'pending' })

const orderApi = new OrderApi()
await orderApi.createOrder({ order: orderRequest })
```

**Notes:**
- Generated code overwrites all files under `src/generated/api/`
- To customize generation logic, modify `apps/tools/OpenApiToTS.js`
- After first generation, consider committing `openapi.json` for offline development
- 网关聚合的 OpenAPI 文档已按 `/{serviceId}/**` 加上服务前缀（与网关 discovery locator
  路由约定一致），因此生成的请求路径形如 `/mall-catalog-service/product/list`，
  可直接经网关路由到对应微服务。

### Generate Enums

To ensure consistency between frontend and backend enums, generate enum files. The specific script is located at `tools/JEnumToTS.js`. Ensure the backend Java program is placed in the local file directory, then configure `BACKEND_API_ROOT_DIR` in the `.env` file to point to the program directory, and run the following command:

```bash
yarn generate:enum
```

### Generate Contract ABI

To generate and use contract ABI, place the contract ABI files in the contract directory. The specific script is located at `tools/CopyContractABIToTS.js`. Ensure the contract program is placed in the local file directory, then configure `CONTRACT_ROOT_DIR` in the `.env` file to point to the contract directory.

Then, in the contract root directory, run the following command:

```bash
hardhat compile
```

Next, return to the frontend project root directory and run the following command:

```bash
yarn generate:contract:abi
```

## Payment module configuration

### Payment methods

The project supports three payment methods:

| Module | Description | Directory |
|------|------|------|
| WeChat Pay | Android/iOS native request/callback and server API v3 code integrated; build/device verification pending | `modules/wechat-pay-module/` |
| Alipay | Expo Module | `modules/alipay-module/` |
| Stripe | Official RN SDK | `@stripe/stripe-react-native` |
| Unified entry | Unified calling interface | `app/lib/payment/` |

### Configuration steps

#### 1. Install dependencies

```bash
npm install @stripe/stripe-react-native
```

#### 2. Configure the app.json plugin

Add the payment plugin to `expo.plugins` in `app.json`:

```json
{
  "expo": {
    "plugins": [
      ["./plugins/with-payment", {
        "wechatAppId": "wx1234567890",
        "wechatUniversalLink": "https://example.com/wechat/",
        "alipayAppId": "2021001234567890"
      }]
    ]
  }
}
```

#### 3. iOS SDK configuration (required)

Alipay iOS is linked through the `AlipaySDK-iOS` CocoaPods dependency. WeChat OpenSDK can be staged with `scripts/download-sdks.js`, and iOS `WXApi` registration, payment dispatch, and URL/Universal Link response handling are implemented through the Expo AppDelegate subscriber. Set `EXPO_PUBLIC_WECHAT_UNIVERSAL_LINK` to the HTTPS Universal Link configured in the WeChat Open Platform console. `EXPO_PUBLIC_WECHAT_APP_ID` must match the server-side `WECHAT_PAY_APP_ID`.

**Download SDKs automatically**
```bash
# Runs the script to automatically download, verify, and place the SDKs
yarn setup:ios-sdks
```

What the script does:
1. Reads the pinned WeChat OpenSDK version and download URL from `scripts/download-sdks.js`
2. Downloads the WeChat OpenSDK archive and caches it in `.sdk-cache/` (avoids re-downloading)
3. Verifies SHA256 (if configured)
4. Extracts WeChat OpenSDK into `modules/wechat-pay-module/ios`; Alipay is installed separately through CocoaPods

> **WeChat archive configuration**: The default WeChat OpenSDK URL can be overridden. Set its SHA256 to enable integrity verification:
> ```bash
> WECHAT_IOS_SDK_URL=https://your-cdn.com/WeChatOpenSDK.zip \
> WECHAT_IOS_SHA256=your_archive_sha256 \
>   yarn setup:ios-sdks
> ```

**Reinstall dependencies**
```bash
cd ios && pod install && cd ..
```

**Stripe SDK** is installed via npm, no extra configuration is needed.

**Why not use a package manager like on Android?**

| Platform | Management | Reason |
|------|----------|------|
| Android Alipay | Maven Central dependency | `alipaysdk-android` is linked by the module Gradle file |
| Android WeChat | Maven Central dependency | Pinned `wechat-sdk-android:6.8.0` dependency and generated `WXPayEntryActivity` callback bridge |
| iOS Alipay | CocoaPods dependency | `AlipaySDK-iOS` is declared by the module podspec |
| iOS WeChat | Script-staged XCFramework | The archive is staged locally; native payment request/callback code is integrated |

**Why aren't the SDKs committed to Git?**
1. **Copyright restrictions**: closed-source SDK licenses usually prohibit redistribution
2. **Repository size**: `.xcframework` files are large and would bloat the Git repository
3. **Version locking**: the `version` + `sha256` fields in the script control versions more precisely than committing binaries

#### 4. Android SDK configuration

Alipay Android and WeChat Android are linked through pinned Maven Central dependencies. The WeChat module sends native payment requests and waits for the generated callback activity to receive the response. The server implements API v3 App Pay creation, notification verification/decryption, and order-number queries. WeChat remains disabled by default until merchant credentials and a mounted private key are configured; native builds and real-device callbacks are not yet verified.

| Payment method | Gradle dependency |
|---------|------------|
| WeChat Pay | `com.tencent.mm.opensdk:wechat-sdk-android:6.8.0` |
| Alipay | `com.alipay.sdk:alipaysdk-android:15.8.43` |

To update versions, modify the corresponding module's `build.gradle` file.

### Payment page

Payment entry page: `app/checkout.tsx`

Flow:
```
Cart → Checkout page (/checkout) → Choose payment method → Get payment params → Invoke payment → Verify result
```

### Notes

1. **Interfaces required**: the backend must implement the interfaces above, otherwise payment cannot complete
2. **Payment results must be verified**: after receiving the payment-success callback, the client must call `/api/pay/verify`
3. **iOS URL Scheme**: WeChat `wx` + AppID, Alipay `alipay` + AppID
4. **Android callback Activity**: the `with-payment` config plugin generates `WXPayEntryActivity` under the application package and registers it with `singleTask`; Alipay handles its callback automatically
5. **Universal Link**: WeChat Pay requires configuring the app's associated Universal Link

## Static code quality gate

Run `yarn quality:code` from this application directory to scan the client and admin source trees. The check covers TypeScript, TSX, JavaScript, JSX, Vue, HTML, CSS, and SCSS files across both application trees. It enforces a maximum of 500 lines per source file and 20 lines per function, checks TypeScript/JavaScript syntax, and rejects source comments under CODE_PRICEPLES. Generated code, tests, locale files, build output, and dependency directories are excluded. Native Kotlin and Swift sources are not parsed by this TypeScript-based gate and require their platform toolchains. Run the root `yarn quality:browser` gate for structure, responsive layout, visual baselines, accessibility, and browser performance.
