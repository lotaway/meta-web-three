const { withInfoPlist } = require('@expo/config-plugins')

module.exports = (config, {
  wechatAppId,
  alipayAppId
} = {}) => {
  if (wechatAppId) {
    config = withWechatConfig(config, wechatAppId)
  }

  if (alipayAppId) {
    config = withAlipayConfig(config, alipayAppId)
  }

  return config
}

function withWechatConfig(config, appId) {
  return withInfoPlist(config, c => {
    c.modResults.CFBundleURLTypes = c.modResults.CFBundleURLTypes || []
    c.modResults.CFBundleURLTypes.push({
      CFBundleURLSchemes: [`wx${appId}`]
    })
    c.modResults.LSApplicationQueriesSchemes = [
      ...new Set([...(c.modResults.LSApplicationQueriesSchemes || []), 'weixin', 'weixinULAPI'])
    ]
    return c
  })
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
