#!/usr/bin/env node

const fs = require('fs')
const path = require('path')
const https = require('https')
const crypto = require('crypto')
const { execFileSync } = require('node:child_process')

const SDK_CONFIG = {
    ios: {
        wechat: {
            name: 'WeChatOpenSDK',
            version: '2.0.5',
            url: process.env.WECHAT_IOS_SDK_URL || 'https://dldir1.qq.com/WechatWebDev/opensdk/OpenSDK2.0.5.zip',
            sha256: process.env.WECHAT_IOS_SHA256 || '',
            targetDir: path.join(__dirname, '../modules/wechat-pay-module/ios'),
            frameworkName: 'WeChatOpenSDK.xcframework',
            downloadType: 'direct',
        },
        alipay: {
            name: 'AlipaySDK',
            version: 'CocoaPods',
            downloadType: 'cocoapods',
            cocoapodName: 'AlipaySDK-iOS',
        },
    },
    android: {
        wechat: {
            name: 'WeChat SDK',
            version: '6.8.0',
            url: process.env.WECHAT_ANDROID_SDK_URL || '',
            sha256: process.env.WECHAT_ANDROID_SHA256 || '',
            targetDir: path.join(__dirname, '../modules/wechat-pay-module/android/libs'),
            fileName: 'libwechat-sdk-core.aar',
            downloadType: 'maven',
            mavenDependency: 'com.tencent.mm.opensdk:wechat-sdk-android:6.8.0',
        },
        alipay: {
            name: 'Alipay SDK',
            version: '15.8.43',
            integrated: true,
            url: process.env.ALIPAY_ANDROID_SDK_URL || '',
            sha256: process.env.ALIPAY_ANDROID_SHA256 || '',
            targetDir: path.join(__dirname, '../modules/alipay-module/android/libs'),
            fileName: 'alipaysdk-android-15.8.43.aar',
            downloadType: 'maven',
            mavenDependency: 'com.alipay.sdk:alipaysdk-android:15.8.43',
        },
    },
}

const CACHE_DIR = process.env.SDK_CACHE_DIR || path.join(__dirname, '../.sdk-cache')

function ensureDir(dir) {
    if (!fs.existsSync(dir)) {
        fs.mkdirSync(dir, { recursive: true })
    }
}

function sha256File(filePath) {
    return new Promise((resolve, reject) => {
        const hash = crypto.createHash('sha256')
        const stream = fs.createReadStream(filePath)
        stream.on('data', chunk => hash.update(chunk))
        stream.on('error', reject)
        stream.on('end', () => resolve(hash.digest('hex')))
    })
}

function removeFile(filePath) {
    if (fs.existsSync(filePath)) fs.unlinkSync(filePath)
}

function rejectDownload(file, dest, reject, error) {
    file.destroy()
    removeFile(dest)
    reject(error)
}

function followDownloadRedirect(response, file, dest, url, redirectCount, resolve, reject) {
    const location = response.headers.location
    response.resume()
    file.destroy()
    removeFile(dest)
    if (!location) return reject(new Error('Redirect response missing location'))
    downloadFile(new URL(location, url).toString(), dest, redirectCount + 1).then(resolve).catch(reject)
}

function handleDownloadResponse(response, file, dest, url, redirectCount, resolve, reject) {
    if ([301, 302, 303, 307, 308].includes(response.statusCode)) {
        return followDownloadRedirect(response, file, dest, url, redirectCount, resolve, reject)
    }
    if (response.statusCode !== 200) {
        response.resume()
        return rejectDownload(file, dest, reject, new Error(`HTTP ${response.statusCode}`))
    }
    response.pipe(file)
    file.on('finish', () => file.close(resolve))
}

function downloadFile(url, dest, redirectCount = 0) {
    return new Promise((resolve, reject) => {
        if (redirectCount > 5) return reject(new Error('Too many download redirects'))
        let downloadUrl
        try {
            downloadUrl = new URL(url)
        } catch (error) {
            return reject(new Error('Invalid SDK download URL', { cause: error }))
        }
        if (downloadUrl.protocol !== 'https:') return reject(new Error('SDK downloads must use HTTPS'))
        const file = fs.createWriteStream(dest)
        const request = https.get(downloadUrl, { timeout: 120000 }, response => {
            handleDownloadResponse(response, file, dest, url, redirectCount, resolve, reject)
        })
        request.on('error', error => rejectDownload(file, dest, reject, error))
        request.setTimeout(120000, () => request.destroy(new Error('Download timed out')))
        file.on('error', error => rejectDownload(file, dest, reject, error))
    })
}

function unzip(zipPath, extractTo) {
    ensureDir(extractTo)
    try {
        execFileSync('unzip', ['-o', '-q', zipPath, '-d', extractTo], { stdio: 'inherit' })
    } catch (error) {
        throw new Error('SDK archive extraction failed', { cause: error })

    }
}

function findFile(dir, fileName) {
    const entries = fs.readdirSync(dir, { withFileTypes: true })
    for (const entry of entries) {
        const fullPath = path.join(dir, entry.name)
        if (entry.isFile() && entry.name === fileName) {
            return fullPath
        }
        if (entry.isDirectory()) {
            const found = findFile(fullPath, fileName)
            if (found) return found
        }
    }
    return null
}

function findFramework(dir, frameworkName) {
    const entries = fs.readdirSync(dir, { withFileTypes: true })
    for (const entry of entries) {
        const fullPath = path.join(dir, entry.name)
        if (entry.isDirectory() && entry.name === frameworkName) {
            return fullPath
        }
        if (entry.isDirectory()) {
            const found = findFramework(fullPath, frameworkName)
            if (found) return found
        }
    }
    return null
}

async function downloadIOSSDK(key, config) {
    console.log(`\n📦 iOS - ${config.name} v${config.version}`)
    if (config.downloadType === 'direct') return downloadIOSFramework(key, config)
    if (config.downloadType === 'cocoapods') return logCocoaPods(config)
    if (config.downloadType === 'manual') logManualSDK(config)
}

async function downloadIOSFramework(key, config) {
    const frameworkPath = path.join(config.targetDir, config.frameworkName)
    if (fs.existsSync(frameworkPath)) {
        console.log(`  ✅ Already exists: ${frameworkPath}`)
        return
    }
    await downloadDirectSDK(key, config, '.zip', extractDir => findFramework(extractDir, config.frameworkName))
}

function logCocoaPods(config) {
    console.log('  ⚠️  Please install via CocoaPods:')
    console.log(`     pod '${config.cocoapodName}'`)
}

function logManualSDK(config) {
    console.log(`  ⚠️  No download URL configured for ${config.name}`)
    console.log('  💡 Please download manually, see README.md for instructions:')
    console.log('     https://github.com/lotaway/meta-web-three/blob/master/apps/client/README.md')
    console.log(`     Then place ${config.frameworkName || config.fileName} to: ${config.targetDir || 'the module SDK directory'}`)
}

async function downloadAndroidSDK(key, config) {
    console.log(`\n📦 Android - ${config.name} v${config.version}`)
    if (config.integrated) {
        console.log('  ✅ Dependency is already declared in the module Gradle file')
        return
    }
    const filePath = path.join(config.targetDir, config.fileName)
    if (fs.existsSync(filePath)) {
        console.log(`  ✅ Already exists: ${filePath}`)
        return
    }
    if (config.downloadType === 'direct') {
        await downloadDirectSDK(key, config, '.aar', extractDir => findFile(extractDir, config.fileName))
        return
    }
    if (config.downloadType === 'maven') return logMavenDependency(config)
    if (config.downloadType === 'manual') logManualSDK(config)
}

function logMavenDependency(config) {
    console.log('  ⚠️  Recommended: Use Maven dependency in build.gradle')
    console.log(`     implementation '${config.mavenDependency}'`)
    console.log('\n  💡 Alternatively, download manually, see README.md:')
    console.log(`     Then place ${config.fileName} to: ${config.targetDir}`)
}

function buildCachePath(key, config, fileExtension) {
    return path.join(CACHE_DIR, `${key}-${config.version}${fileExtension}`)
}

async function ensureCachedDownload(config, cachePath) {
    if (fs.existsSync(cachePath)) {
        console.log(`  📋 Using cache: ${cachePath}`)
        return
    }
    console.log('  ⬇️  Downloading SDK...')
    try {
        await downloadFile(config.url, cachePath)
    } catch (error) {
        console.error(`  ❌ Download failed: ${error.message}`)
        console.error(`  💡 Tip: Please download manually and place at: ${cachePath}`)
        throw error
    }
}

async function verifyChecksum(config, cachePath) {
    const actual = await sha256File(cachePath)
    if (!config.sha256) {
        console.log('  ⚠️  SHA256 not configured, skipping verification')
        console.log(`     Current SHA256: ${actual}`)
        return
    }
    if (actual.toLowerCase() !== config.sha256.toLowerCase()) {
        removeFile(cachePath)
        throw new Error(`SHA256 verification failed! Expected: ${config.sha256}, Actual: ${actual}`)
    }
    console.log('  🔐 SHA256 verified')
}

function installArchive(key, config, cachePath, findFn) {
    const extractDir = path.join(CACHE_DIR, `${key}-${config.version}-extracted`)
    console.log('  📂 Extracting...')
    try {
        unzip(cachePath, extractDir)
        const found = findFn(extractDir)
        if (!found) throw new Error('Could not find required file in extracted directory')
        ensureDir(config.targetDir)
        const destPath = path.join(config.targetDir, path.basename(found))
        fs.cpSync(found, destPath, { recursive: true })
        console.log(`  ✅ Placed at: ${destPath}`)
    } finally {
        fs.rmSync(extractDir, { recursive: true, force: true })
    }
}

function installFile(config, cachePath) {
    ensureDir(config.targetDir)
    const fileName = config.fileName || path.basename(cachePath)
    const destPath = path.join(config.targetDir, fileName)
    fs.copyFileSync(cachePath, destPath)
    console.log(`  ✅ Copied to: ${destPath}`)
}

function installCachedSDK(key, config, cachePath, findFn) {
    if (cachePath.endsWith('.zip')) return installArchive(key, config, cachePath, findFn)
    installFile(config, cachePath)
}

async function downloadDirectSDK(key, config, fileExtension, findFn) {
    if (!config.url) {
        console.log('  ⚠️  No download URL configured')
        return
    }
    ensureDir(CACHE_DIR)
    const cachePath = buildCachePath(key, config, fileExtension)
    await ensureCachedDownload(config, cachePath)
    await verifyChecksum(config, cachePath)
    installCachedSDK(key, config, cachePath, findFn)
}

function logHeader() {
    console.log('========================================')
    console.log('  Mobile SDK Auto Download Tool')
    console.log('========================================')
}

function selectPlatforms(args) {
    const platforms = []
    if (args.includes('--ios')) platforms.push('ios')
    if (args.includes('--android')) platforms.push('android')
    return platforms.length > 0 ? platforms : ['ios', 'android']
}

async function downloadSDK(platform, key) {
    const config = SDK_CONFIG[platform][key]
    if (platform === 'ios') return downloadIOSSDK(key, config)
    return downloadAndroidSDK(key, config)
}

async function downloadPlatform(platform) {
    console.log(`\n=== ${platform.toUpperCase()} Platform ===`)
    for (const key of Object.keys(SDK_CONFIG[platform])) {
        await downloadSDK(platform, key)
    }
}

function logFooter() {
    console.log('\n========================================')
    console.log('  All Done!')
    console.log('========================================')
}

function logNextSteps() {
    console.log('\nNext Steps:')
    console.log('  iOS: cd ios && pod install && cd ..')
    console.log('  Android: cd android && ./gradlew clean build')
}

async function main() {
    logHeader()
    for (const platform of selectPlatforms(process.argv.slice(2))) {
        await downloadPlatform(platform)
    }
    logFooter()
    logNextSteps()
}

main().catch(error => {
    console.error('\n❌ Error:', error)
    process.exitCode = 1
})
