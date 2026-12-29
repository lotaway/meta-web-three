const fs = require('node:fs')
const path = require('node:path')
const { execSync } = require('node:child_process')
const archiver = require('archiver')

const currentDir = process.cwd()
const defaultOutputDir = 'out'
const configPath = path.join(currentDir, 'next.config.js')
const folderName = getOutputDir()
const folderPath = path.join(currentDir, folderName)

function getOutputDir() {
  if (!fs.existsSync(configPath)) return defaultOutputDir
  const config = require(configPath)
  return config.distDir ?? defaultOutputDir
}

function getCurrentBranch() {
  return execSync('git rev-parse --abbrev-ref HEAD').toString().trim()
}

function getCurrentCommitHash() {
  return execSync('git rev-parse HEAD').toString().trim()
}

function createArchive() {
  return archiver('zip', { zlib: { level: 9 } })
}

function waitForArchive(output, archive) {
  return new Promise((resolve, reject) => {
    output.once('close', resolve)
    output.once('error', reject)
    archive.once('error', reject)
    archive.pipe(output)
    archive.directory(folderPath, folderName)
    archive.finalize().catch(reject)
  })
}

async function createZip() {
  const branch = getCurrentBranch().split('/').pop().trim()
  const commitHash = getCurrentCommitHash().slice(-8)
  const zipFileName = `${path.basename(currentDir)}-${folderName}-${branch}-${commitHash}.zip`
  const outputPath = path.join(currentDir, zipFileName)
  const output = fs.createWriteStream(outputPath, { flags: 'w' })
  await waitForArchive(output, createArchive())
  process.stdout.write(`Zip package created: ${zipFileName}.\n`)
}

function reportPackagingFailure(error) {
  console.error('Failed to create zip package:', error)
  process.exitCode = 1
}

if (!fs.existsSync(folderPath)) {
  console.error(`Directory ${folderName} does not exist.`)
  process.exitCode = 1
} else {
  createZip().catch(reportPackagingFailure)
}
