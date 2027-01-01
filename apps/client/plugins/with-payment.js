const {
  withInfoPlist,
  withEntitlementsPlist,
  withAndroidManifest,
  withDangerousMod
} = require('@expo/config-plugins')
const fs = require('fs')
const path = require('path')

const WECHAT_WXPAY_ENTRY_ACTIVITY_SOURCE = `package __PACKAGE__.wxapi;

import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Bundle;
import com.tencent.mm.opensdk.constants.ConstantsAPI;
import com.tencent.mm.opensdk.modelbase.BaseReq;
import com.tencent.mm.opensdk.modelbase.BaseResp;
import com.tencent.mm.opensdk.openapi.IWXAPI;
import com.tencent.mm.opensdk.openapi.IWXAPIEventHandler;
import com.tencent.mm.opensdk.openapi.WXAPIFactory;
import expo.modules.wechatpaymodule.WechatPayModule;

public class WXPayEntryActivity extends Activity implements IWXAPIEventHandler {
    private String appId;
    private IWXAPI api;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        try {
            appId = getPackageManager().getApplicationInfo(getPackageName(), PackageManager.GET_META_DATA)
                    .metaData.getString("com.metawebthree.wechat.APP_ID");
        } catch (PackageManager.NameNotFoundException exception) {
            finish();
            return;
        }
        if (appId == null || appId.isEmpty()) {
            finish();
            return;
        }
        api = WXAPIFactory.createWXAPI(this, appId, false);
        api.registerApp(appId);
        if (!api.handleIntent(getIntent(), this)) {
            WechatPayModule.dispatchPaymentResult(-1, "WeChat rejected the payment callback intent");
            finish();
        }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        if (api != null) {
            if (!api.handleIntent(intent, this)) {
                WechatPayModule.dispatchPaymentResult(-1, "WeChat rejected the payment callback intent");
                finish();
            }
        }
    }

    @Override
    public void onReq(BaseReq request) {
    }

    @Override
    public void onResp(BaseResp response) {
        if (response.getType() == ConstantsAPI.COMMAND_PAY_BY_WX) {
            WechatPayModule.dispatchPaymentResult(response.errCode, response.errStr);
            finish();
        }
    }
}
`

function applyWechatInfoPlist(config, appId, universalLink) {
  return withInfoPlist(config, c => {
    c.modResults.WeChatAppId = appId
    if (universalLink) c.modResults.WeChatUniversalLink = universalLink
    c.modResults.CFBundleURLTypes = c.modResults.CFBundleURLTypes || []
    c.modResults.CFBundleURLTypes.push({ CFBundleURLSchemes: ['wx' + appId] })
    c.modResults.LSApplicationQueriesSchemes = [...new Set([...(c.modResults.LSApplicationQueriesSchemes || []), 'weixin', 'weixinULAPI'])]
    return c
  })
}

function applyWechatUniversalLink(config, universalLink) {
  const url = new URL(universalLink)
  if (url.protocol !== 'https:' || !url.hostname) throw new Error('WeChat Universal Link must be a valid HTTPS URL')
  return withEntitlementsPlist(config, c => {
    const domains = c.modResults['com.apple.developer.associated-domains'] || []
    const domain = 'applinks:' + url.hostname
    c.modResults['com.apple.developer.associated-domains'] = [...new Set([...domains, domain])]
    return c
  })
}

function mergeWechatMetadata(application, appId) {
  const metadataName = 'com.metawebthree.wechat.APP_ID'
  const appIdMetadata = application['meta-data'].find(item => item.$['android:name'] === metadataName)
  const metadata = appIdMetadata || { $: { 'android:name': metadataName } }
  metadata.$['android:value'] = appId
  if (!appIdMetadata) application['meta-data'].push(metadata)
}

function mergeWechatPayActivity(application, packageName) {
  const activityName = '.wxapi.WXPayEntryActivity'
  const existing = application.activity.find(activity => activity.$['android:name'] === activityName)
  const activity = existing || { $: { 'android:name': activityName } }
  Object.assign(activity.$, {
    'android:exported': 'true',
    'android:taskAffinity': packageName,
    'android:launchMode': 'singleTask',
    'android:theme': '@android:style/Theme.Translucent.NoTitleBar'
  })
  if (!existing) application.activity.push(activity)
}

function applyWechatAndroidManifest(config, appId) {
  return withAndroidManifest(config, c => {
    const application = c.modResults.manifest.application[0]
    application.activity = application.activity || []
    application['meta-data'] = application['meta-data'] || []
    mergeWechatMetadata(application, appId)
    mergeWechatPayActivity(application, config.android.package)
    return c
  })
}

async function writeWechatEntryActivity(c) {
  const packageName = c.android.package
  const sourceDirectory = path.join(c.modRequest.platformProjectRoot, 'app/src/main/java', packageName.replace(/\./g, '/'), 'wxapi')
  fs.mkdirSync(sourceDirectory, { recursive: true })
  fs.writeFileSync(path.join(sourceDirectory, 'WXPayEntryActivity.java'), WECHAT_WXPAY_ENTRY_ACTIVITY_SOURCE.replaceAll('__PACKAGE__', packageName))
  return c
}

function withWechatConfig(config, appId, universalLink) {
  config = applyWechatInfoPlist(config, appId, universalLink)
  if (universalLink) config = applyWechatUniversalLink(config, universalLink)
  config = applyWechatAndroidManifest(config, appId)
  return withDangerousMod(config, ['android', writeWechatEntryActivity])
}

function withAlipayConfig(config, appId) {
  return withInfoPlist(config, c => {
    c.modResults.CFBundleURLTypes = c.modResults.CFBundleURLTypes || []
    c.modResults.CFBundleURLTypes.push({ CFBundleURLSchemes: ['alipay' + appId] })
    return c
  })
}

module.exports = (config, {
  wechatAppId,
  wechatUniversalLink,
  alipayAppId
} = {}) => {
  if (wechatAppId) config = withWechatConfig(config, wechatAppId, wechatUniversalLink)
  if (alipayAppId) config = withAlipayConfig(config, alipayAppId)
  return config
}
