const { withInfoPlist, withAndroidManifest, withDangerousMod } = require('@expo/config-plugins')
const fs = require('fs')
const path = require('path')

const WECHAT_PAY_ACTIVITY_SOURCE = `package __PACKAGE__.wxapi;

import android.app.Activity;
import android.os.Bundle;
import com.tencent.mm.opensdk.modelbase.WXPayEntry;
import com.tencent.mm.opensdk.openapi.IWXAPI;
import com.tencent.mm.opensdk.openapi.WXAPIFactory;

public class WXPayEntryActivity extends Activity implements WXPayEntry {
    private IWXAPI api;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        api = WXAPIFactory.createWXAPI(this, getPackageName());
        api.handleIntent(getIntent(), this);
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        api.handleIntent(intent, this);
    }

    @Override
    protected void onResume() {
        super.onResume();
    }

    public void onReq(com.tencent.mm.opensdk.modelbase.BaseReq req) {
    }

    public void onPayResult(int errCode) {
        setResult(errCode);
        finish();
    }
}`

function applyWechatInfoPlist(config, appId) {
  return withInfoPlist(config, c => {
    c.modResults.CFBundleURLTypes = c.modResults.CFBundleURLTypes || []
    c.modResults.CFBundleURLTypes.push({ CFBundleURLSchemes: [`wx${appId}`] })
    return c
  })
}

function applyWechatManifest(config) {
  return withAndroidManifest(config, c => {
    const app = c.modResults.manifest.application[0]
    app.activity = app.activity || []
    app.activity.push({ $: { 'android:name': '.wxapi.WXPayEntryActivity', 'android:exported': 'true' } })
    return c
  })
}

async function writeWechatPayActivity(c) {
  const pkg = c.android.package
  const dir = path.join(c.modRequest.platformProjectRoot, 'app/src/main/java', pkg.replace(/\./g, '/'), 'wxapi')
  fs.mkdirSync(dir, { recursive: true })
  fs.writeFileSync(path.join(dir, 'WXPayEntryActivity.java'), WECHAT_PAY_ACTIVITY_SOURCE.replaceAll('__PACKAGE__', pkg))
  return c
}

module.exports = (config, { appId }) => {
  config = applyWechatInfoPlist(config, appId)
  config = applyWechatManifest(config)
  return withDangerousMod(config, ['android', writeWechatPayActivity])
}
