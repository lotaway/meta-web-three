

const { getDefaultConfig } = require('expo/metro-config')

const config = getDefaultConfig(__dirname)

config.resolver.blockList = [
  /.*\/__tests__\/.*/,
  /.*\.(test|spec)\.[jt]sx?$/,
]

module.exports = config
