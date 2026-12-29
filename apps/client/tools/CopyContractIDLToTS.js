const path = require('node:path')
const fs = require('node:fs')
const dotenv = require('dotenv')

dotenv.config({ path: path.resolve(__dirname, '../.env.development') })
dotenv.config({ path: path.resolve(__dirname, '../.env.local') })

const CONTRACT_PROJECT_PATH = path.resolve(__dirname, process.env.CONTRACT_ROOT_DIR ?? '../../contract')
const TARGET_PATH = path.resolve(__dirname, '../src/generated/contract')
const typeSrcDir = path.resolve(CONTRACT_PROJECT_PATH, 'target/types')
const typeDestDir = path.resolve(TARGET_PATH, 'types')

function isIDLTSFile(content) {
  const hasTypeDefinition = /export\\s+type\\s+\\w+\\s*=\\s*{/.test(content)
  const hasExportObject = /export\\s+const\\s+\\w+(:\\s*\\w+)?\\s*=\\s*{/.test(content)
  const hasVersion = /[\"']?version[\"']?\\s*:\\s*[\"']\\d+\\.\\d+\\.\\d+[\"']/.test(content)
  const hasInstructions = /[\"']?instructions[\"']?\\s*:\\s*\\[/.test(content)
  const hasAccounts = /[\"']?accounts[\"']?\\s*:\\s*\\[/.test(content)
  const hasTypes = /[\"']?types[\"']?\\s*:\\s*\\[/.test(content)

  return hasTypeDefinition && hasExportObject && hasVersion && hasInstructions && hasAccounts && hasTypes
}

async function copyIDLFile(file) {
  if (path.extname(file) !== '.ts') return false

  const sourcePath = path.resolve(typeSrcDir, file)
  const targetPath = path.resolve(typeDestDir, file)
  const content = await fs.promises.readFile(sourcePath, 'utf8')

  if (!isIDLTSFile(content)) return false

  await fs.promises.copyFile(sourcePath, targetPath)
  console.log(`Copied ${file} to generated contract types`)
  return true
}

async function copyIDLFiles() {
  const files = await fs.promises.readdir(typeSrcDir)
  await fs.promises.mkdir(typeDestDir, { recursive: true })

  let copied = 0
  for (const file of files) {
    if (await copyIDLFile(file)) copied += 1
  }

  if (copied === 0) throw new Error(`No Anchor IDL TypeScript files found in ${typeSrcDir}`)
  console.log(`Copied ${copied} Anchor IDL TypeScript files`)
}

copyIDLFiles().catch(error => {
  console.error('Failed to copy Anchor IDL TypeScript files:', error)
  process.exitCode = 1
})
