const { withAppBuildGradle, withProjectBuildGradle } = require('@expo/config-plugins')

const BUILD_CONFIG_FIELDS = [
  { type: 'boolean', name: 'IS_NEW_ARCHITECTURE_ENABLED', value: 'true' },
  { type: 'boolean', name: 'USE_HERMES', value: 'true' },
]

function injectBuildConfigFields(contents) {
  const buildTypesRegex = /buildTypes\s*{[\s\S]*?}/gm
  const match = contents.match(buildTypesRegex)
  if (!match) return contents
  const injection = BUILD_CONFIG_FIELDS.map(f => `        buildConfigField "${f.type}", "${f.name}", "${f.value}"`).join('\n')
  return contents.replace(buildTypesRegex, matchStr => matchStr.includes('buildConfigField') ? matchStr : matchStr.replace(/}/, `${injection}\n    }`))
}

const withAppBuildConfig = config => withAppBuildGradle(config, c => {
  c.modResults.contents = injectBuildConfigFields(c.modResults.contents)
  return c
})

const withProjectBuildSettings = config => withProjectBuildGradle(config, c => c)

const withNativeBuildConfig = config => {
  if (process.env.SKIP_NATIVE_INJECT === '1') {
    console.log('🔧 Skipping native config injection (SKIP_NATIVE_INJECT=1)')
    return config
  }
  config = withAppBuildConfig(config)
  config = withProjectBuildSettings(config)
  return config
}

module.exports = withNativeBuildConfig
