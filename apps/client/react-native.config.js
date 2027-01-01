const path = require('path')
const fs = require('fs')

const projectRoot = __dirname
const moduleRoots = ['modules', 'turbo-module']

function hasPodspec(directory) {
  if (!fs.existsSync(directory)) return false
  return fs.readdirSync(directory).some(file => file.endsWith('.podspec'))
}

function toModuleName(name) {
  return name.replace(/-/g, '').replace(/^([a-z])/, (_, c) => c.toUpperCase()).replace(/([a-z])([A-Z])/g, '$1$2')
}

function collectLocalModules(rootName) {
  const rootPath = path.join(projectRoot, rootName)
  if (!fs.existsSync(rootPath)) return []
  return fs.readdirSync(rootPath, { withFileTypes: true })
    .filter(entry => entry.isDirectory() && hasPodspec(path.join(rootPath, entry.name, 'ios')))
    .map(entry => ({ name: toModuleName(entry.name), root: path.join(rootPath, entry.name) }))
}

function getLocalModules() {
  return moduleRoots.flatMap(collectLocalModules)
}

module.exports = {
  dependencies: getLocalModules().reduce((acc, mod) => {
    acc[mod.name] = { root: mod.root }
    return acc
  }, {}),
}
