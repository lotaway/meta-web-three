const fs = require('node:fs')
const path = require('node:path')
const { execSync } = require('node:child_process')
const dotenv = require('dotenv')

dotenv.config({ path: path.resolve(__dirname, '../.env.development') })
dotenv.config({ path: path.resolve(__dirname, '../.env.local') })

const contractProjectPath = path.resolve(__dirname, process.env.CONTRACT_ROOT_DIR ?? '../../contract')
const contractsPath = path.join(contractProjectPath, 'artifacts/contracts')
const targetPath = path.resolve(__dirname, '../src/generated/contract')

function isContractArtifact(file) {
  return file.endsWith('.json') && !file.endsWith('.dbg.json')
}

function writeAbiFiles(file) {
  const filePath = path.join(contractsPath, file)
  const content = JSON.parse(fs.readFileSync(filePath, 'utf8'))
  const contractName = path.basename(file, '.json')
  const abiPath = path.join(targetPath, `${contractName}Abi.ts`)
  const jsonPath = path.join(targetPath, `${contractName}.json`)
  fs.writeFileSync(abiPath, `export const ${contractName}Abi = ${JSON.stringify(content.abi, null, 2)} as const;\n`)
  fs.writeFileSync(jsonPath, JSON.stringify(content))
  console.log(`Generated ${abiPath} and ${jsonPath}`)
}

function copyAbiFiles() {
  fs.mkdirSync(targetPath, { recursive: true })
  fs.readdirSync(contractsPath, { recursive: true }).filter(isContractArtifact).forEach(writeAbiFiles)
}

function getTypechainCommand() {
  const typechain = `npx typechain --target ethers-v6 --out-dir ${targetPath}/types ${targetPath}/*.json`
  return process.platform === 'win32' ? `set NODE_ENV=production && ${typechain}` : `NODE_ENV=production ${typechain}`
}

function generateContractTypeFiles() {
  console.log('Generating contract ABI and type files.')
  execSync(getTypechainCommand(), { shell: true })
  console.log('Contract ABI and type generation completed.')
}

function main() {
  copyAbiFiles()
  generateContractTypeFiles()
}

try {
  main()
  console.log('Done.')
} catch (error) {
  console.error('Contract ABI generation failed:', error)
  process.exitCode = 1
}
