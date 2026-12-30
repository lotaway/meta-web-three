const {
  withInfoPlist,
  withEntitlementsPlist,
  withAndroidManifest,
  withDangerousMod
} = require('@expo/config-plugins')
const fs = require('fs')
const path = require('path')

module.exports = (config, {
  wechatAppId,
  wechatUniversalLink,
  alipayAppId
} = {}) => {
  if (wechatAppId) {
    config = withWechatConfig(config, wechatAppId, wechatUniversalLink)
  }

  if (alipayAppId) {
    config = withAlipayConfig(config, alipayAppId)
  }

  return config
}

function withWechatConfig(config, appId, universalLink) {
  config = withInfoPlist(config, c => {
    c.modResults.WeChatAppId = appId
    if (universalLink) c.modResults.WeChatUniversalLink = universalLink
    c.modResults.CFBundleURLTypes = c.modResults.CFBundleURLTypes || []
    c.modResults.CFBundleURLTypes.push({
      CFBundleURLSchemes: [`wx${appId}`]
    })
    c.modResults.LSApplicationQueriesSchemes = [
      ...new Set([...(c.modResults.LSApplicationQueriesSchemes || []), 'weixin', 'weixinULAPI'])
    ]
    return c
  })

  if (universalLink) {
    const url = new URL(universalLink)
    if (url.protocol !== 'https:' || !url.hostname) {
      throw new Error('WeChat Universal Link must be a valid HTTPS URL')
    }
    config = withEntitlementsPlist(config, c => {
      const domains = c.modResults['com.apple.developer.associated-domains'] || []
      const domain = `applinks:${url.hostname}`
      c.modResults['com.apple.developer.associated-domains'] = [...new Set([...domains, domain])]
      return c
    })
  }

  config = withAndroidManifest(config, c => {
    const application = c.modResults.manifest.application[0]
    application.activity = application.activity || []
    const activityName = '.wxapi.WXPayEntryActivity'
    const existing = application.activity.find(activity => activity.$['android:name'] === activityName)
    const activity = existing || { $: { 'android:name': activityName } }
    Object.assign(activity.$, {
      'android:exported': 'true',
      'android:taskAffinity': config.android.package,
      'android:launchMode': 'singleTask',
      'android:theme': '@android:style/Theme.Translucent.NoTitleBar'
    })
    if (!existing) application.activity.push(activity)
    return c
  })

  return withDangerousMod(config, ['android', async c => {
    const packageName = c.android.package
    const sourceDirectory = path.join(
      c.modRequest.platformProjectRoot,
      'app/src/main/java',
      packageName.replace(/\./g, '/'),
      'wxapi'
    )
    fs.mkdirSync(sourceDirectory, { recursive: true })
    const activitySource = `package ${packageName}.wxapi;

import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;
import com.tencent.mm.opensdk.constants.ConstantsAPI;
import com.tencent.mm.opensdk.modelbase.BaseReq;
import com.tencent.mm.opensdk.modelbase.BaseResp;
import com.tencent.mm.opensdk.openapi.IWXAPI;
import com.tencent.mm.opensdk.openapi.IWXAPIEventHandler;
import com.tencent.mm.opensdk.openapi.WXAPIFactory;
import expo.modules.wechatpaymodule.WechatPayModule;

public class WXPayEntryActivity extends Activity implements IWXAPIEventHandler {
    private static final String APP_ID = ${JSON.stringify(appId)};
    private IWXAPI api;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        api = WXAPIFactory.createWXAPI(this, APP_ID, false);
        api.registerApp(APP_ID);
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
    fs.writeFileSync(path.join(sourceDirectory, 'WXPayEntryActivity.java'), activitySource)
    return c
  }])
}

function withAlipayConfig(config, appId) {
  return withInfoPlist(config, c => {
    c.modResults.CFBundleURLTypes = c.modResults.CFBundleURLTypes || []
    c.modResults.CFBundleURLTypes.push({
      CFBundleURLSchemes: [`alipay${appId}`]
    })
    return c
  })
}
