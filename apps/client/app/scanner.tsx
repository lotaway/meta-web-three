import React, { useState, useCallback } from 'react'
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  Alert,
  Platform
} from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useTranslation } from 'react-i18next'
import { useRouter } from 'expo-router'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import * as ImagePicker from 'expo-image-picker'
import ScannerModule, { ScannerModuleView } from 'scanner-module'

type AppColors = typeof Colors.light
type AppRouter = ReturnType<typeof useRouter>
type Translate = ReturnType<typeof useTranslation>['t']
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>
type SetString = React.Dispatch<React.SetStateAction<string>>
type ScanSuccessHandler = (event: { nativeEvent: { data: string } }) => void
type ScanErrorHandler = (event: { nativeEvent: { message: string } }) => void

function showScanResult(data: string, router: AppRouter, t: Translate) {
  const match = data.match(/product\/(\d+)/)
  if (match) {
    const productId = match[1]
    Alert.alert(t('scanner.scan_success'), t('scanner.product_found', { id: productId }), [
      { text: t('common.cancel'), style: 'cancel' },
      { text: t('scanner.view_product'), onPress: () => router.push({ pathname: '/product/[id]', params: { id: productId } }) }
    ])
  } else {
    Alert.alert(t('scanner.result_title'), data, [{ text: t('common.ok') }])
  }
}

async function pickScanImage(t: Translate) {
  const result = await ImagePicker.launchImageLibraryAsync({
    mediaTypes: ImagePicker.MediaTypeOptions.Images,
    allowsEditing: false,
    quality: 1
  })
  if (!result.canceled && result.assets[0]) {
    Alert.alert(
      t('common.tip'),
      Platform.OS === 'web' ? t('scanner.web_image_unsupported') : t('scanner.image_recognition_unavailable')
    )
  }
}

async function startCameraScan(state: ScannerState, t: Translate) {
  state.setError('')
  try {
    const hasPermission = await ScannerModule.requestCameraPermissionAsync()
    if (!hasPermission) return Alert.alert(t('scanner.permission_denied_title'), t('scanner.permission_denied'))
    state.setScanning(true)
    state.setLastResult('')
  } catch (error: unknown) {
    console.error('Failed to request scanner camera permission:', error)
    state.setError(t('scanner.permission_denied'))
    Alert.alert(t('scanner.error_title'), t('scanner.permission_denied'))
  }
}

function useScannerState() {
  const [scanning, setScanning] = useState(false)
  const [lastResult, setLastResult] = useState('')
  const [error, setError] = useState('')
  return { scanning, setScanning, lastResult, setLastResult, error, setError }
}

type ScannerState = ReturnType<typeof useScannerState>

function useScanResultHandler(router: AppRouter, setScanning: SetBoolean, setLastResult: SetString, t: Translate) {
  return useCallback((data: string) => {
    setScanning(false)
    setLastResult(data)
    showScanResult(data, router, t)
  }, [router, setLastResult, setScanning, t])
}

function useScanSuccessHandler(handleScanResult: (data: string) => void) {
  return useCallback((event: { nativeEvent: { data: string } }) => {
    handleScanResult(event.nativeEvent.data)
  }, [handleScanResult])
}

function useScanErrorHandler(setScanning: SetBoolean, setError: SetString, t: Translate) {
  return useCallback((event: { nativeEvent: { message: string } }) => {
    setError(event.nativeEvent.message)
    setScanning(false)
    Alert.alert(t('scanner.error_title'), event.nativeEvent.message)
  }, [setError, setScanning, t])
}

function useScannerHandlers(router: AppRouter, setScanning: SetBoolean, setLastResult: SetString, setError: SetString, t: Translate) {
  const handleScanResult = useScanResultHandler(router, setScanning, setLastResult, t)
  return {
    handleScanSuccess: useScanSuccessHandler(handleScanResult),
    handleError: useScanErrorHandler(setScanning, setError, t)
  }
}

function useScannerController() {
  const { t } = useTranslation()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const router = useRouter()
  const state = useScannerState()
  const handlers = useScannerHandlers(router, state.setScanning, state.setLastResult, state.setError, t)
  return { t, colors, router, ...state, ...handlers }
}

interface ScannerViewProps extends ScannerState {
  t: Translate
  colors: AppColors
  router: AppRouter
  handleScanSuccess: ScanSuccessHandler
  handleError: ScanErrorHandler
  handlePickImage: () => Promise<void>
  handleStartScan: () => Promise<void>
}

function ScannerHeader({ colors, handleBack, t }: { colors: AppColors; handleBack: () => void; t: Translate }) {
  return (
    <View style={[styles.header, { backgroundColor: colors.background, borderBottomColor: colors.border }]}>
      <TouchableOpacity
        style={styles.backBtn}
        onPress={handleBack}
        accessibilityRole="button"
        accessibilityLabel={t('auth.back')}
      >
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('scanner.title')}</Text>
      <View style={styles.headerRight} />
    </View>
  )
}

function ScanFrame() {
  return (
    <View style={styles.scanFrame}>
      <View style={styles.scanCorner} />
      <View style={[styles.scanCorner, styles.scanCornerTopRight]} />
      <View style={[styles.scanCorner, styles.scanCornerBottomLeft]} />
      <View style={[styles.scanCorner, styles.scanCornerBottomRight]} />
    </View>
  )
}

function ScanningView({ scanning, handleScanSuccess, handleError, setScanning, t }: Pick<ScannerViewProps, 'scanning' | 'handleScanSuccess' | 'handleError' | 'setScanning' | 't'>) {
  return (
    <View style={styles.scannerContainer}>
      <ScannerModuleView isScanning={scanning} style={styles.scannerView} onScanSuccess={handleScanSuccess} onError={handleError} />
      <View style={styles.scanOverlay}>
        <ScanFrame />
        <Text style={styles.scanHint}>{t('scanner.scan_hint')}</Text>
        <TouchableOpacity
          accessibilityRole="button"
          accessibilityLabel={t('scanner.stop_scan')}
          style={styles.stopScanBtn}
          onPress={() => setScanning(false)}
        >
          <Text style={styles.stopScanText}>{t('scanner.stop_scan')}</Text>
        </TouchableOpacity>
      </View>
    </View>
  )
}

function LastResultBox({ lastResult, colors, t }: { lastResult: string; colors: AppColors; t: Translate }) {
  return (
    <View style={[styles.resultBox, { backgroundColor: colors.card }]}>
      <Text style={[styles.resultLabel, { color: colors.fontColorLight }]}>{t('scanner.last_result')}</Text>
      <Text style={[styles.resultText, { color: colors.fontColorDark }]} numberOfLines={3}>{lastResult}</Text>
    </View>
  )
}

type IdleViewProps = Pick<ScannerViewProps, 'colors' | 'lastResult' | 'handleStartScan' | 'handlePickImage' | 't'>

function StartScanButton({ colors, handleStartScan, t }: Pick<ScannerViewProps, 'colors' | 'handleStartScan' | 't'>) {
  return (
    <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('scanner.start_scan')} style={[styles.startBtn, { backgroundColor: colors.primary }]} onPress={handleStartScan}>
      <IconSymbol name="camera.viewfinder" size={20} color="#fff" />
      <Text style={styles.startBtnText}>{t('scanner.start_scan')}</Text>
    </TouchableOpacity>
  )
}

function GalleryButton({ colors, handlePickImage, t }: Pick<ScannerViewProps, 'colors' | 'handlePickImage' | 't'>) {
  return (
    <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('scanner.choose_from_gallery')} style={[styles.galleryBtn, { borderColor: colors.border }]} onPress={handlePickImage}>
      <IconSymbol name="photo" size={16} color={colors.fontColorBase} />
      <Text style={[styles.galleryBtnText, { color: colors.fontColorBase }]}>{t('scanner.choose_from_gallery')}</Text>
    </TouchableOpacity>
  )
}

function IdleView({ colors, lastResult, ...actions }: IdleViewProps) {
  return (
    <View style={styles.idleContainer}>
      <IconSymbol name="qrcode" size={80} color={colors.primary} />
      <Text style={[styles.idleTitle, { color: colors.fontColorDark }]}>{actions.t('scanner.idle_title')}</Text>
      <Text style={[styles.idleDesc, { color: colors.fontColorLight }]}>{actions.t('scanner.idle_description')}</Text>
      <StartScanButton {...actions} colors={colors} />
      <GalleryButton {...actions} colors={colors} />
      {lastResult ? <LastResultBox lastResult={lastResult} colors={colors} t={actions.t} /> : null}
    </View>
  )
}

function ScannerView(props: ScannerViewProps) {
  const { colors, router, scanning, setScanning, handleScanSuccess, handleError, t } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <ScannerHeader colors={colors} handleBack={() => router.back()} t={t} />
      <View style={styles.content}>
        {scanning ? (
          <ScanningView scanning={scanning} handleScanSuccess={handleScanSuccess} handleError={handleError} setScanning={setScanning} t={t} />
        ) : (
          <IdleView {...props} />
        )}
      </View>
    </SafeAreaView>
  )
}

export default function ScannerScreen() {
  const controller = useScannerController()
  return (
    <ScannerView
      {...controller}
      handlePickImage={() => pickScanImage(controller.t)}
      handleStartScan={() => startCameraScan(controller, controller.t)}
    />
  )
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 12,
    borderBottomWidth: 1
  },
  backBtn: { padding: 8 },
  headerTitle: {
    flex: 1,
    fontSize: 18,
    fontWeight: '600',
    textAlign: 'center',
    marginRight: 40
  },
  headerRight: { width: 40 },
  content: { flex: 1 },
  scannerContainer: {
    flex: 1,
    backgroundColor: '#000',
    position: 'relative'
  },
  scannerView: {
    flex: 1
  },
  scanOverlay: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: 'center',
    alignItems: 'center'
  },
  scanFrame: {
    width: 250,
    height: 250,
    position: 'relative'
  },
  scanCorner: {
    position: 'absolute',
    width: 40,
    height: 40,
    borderColor: '#fff',
    borderWidth: 3,
    top: 0,
    left: 0,
    borderRightWidth: 0,
    borderBottomWidth: 0
  },
  scanCornerTopRight: {
    top: 0,
    left: 'auto',
    right: 0,
    borderRightWidth: 3,
    borderBottomWidth: 0,
    borderLeftWidth: 0
  },
  scanCornerBottomLeft: {
    top: 'auto',
    bottom: 0,
    left: 0,
    borderRightWidth: 0,
    borderTopWidth: 0,
    borderBottomWidth: 3
  },
  scanCornerBottomRight: {
    top: 'auto',
    bottom: 0,
    left: 'auto',
    right: 0,
    borderRightWidth: 3,
    borderTopWidth: 0,
    borderLeftWidth: 0,
    borderBottomWidth: 3
  },
  scanHint: {
    fontSize: 14,
    marginTop: 24,
    textAlign: 'center',
    color: '#fff'
  },
  stopScanBtn: {
    position: 'absolute',
    bottom: 60,
    backgroundColor: 'rgba(255,255,255,0.2)',
    paddingHorizontal: 24,
    paddingVertical: 12,
    borderRadius: 25
  },
  stopScanText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '600'
  },
  idleContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 40
  },
  idleTitle: {
    fontSize: 22,
    fontWeight: 'bold',
    marginTop: 24
  },
  idleDesc: {
    fontSize: 14,
    marginTop: 8,
    textAlign: 'center',
    lineHeight: 22
  },
  startBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 32,
    paddingVertical: 14,
    borderRadius: 25,
    marginTop: 40,
    gap: 8
  },
  startBtnText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '600'
  },
  galleryBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingVertical: 10,
    borderRadius: 20,
    borderWidth: 1,
    marginTop: 16,
    gap: 6
  },
  galleryBtnText: {
    fontSize: 14
  },
  resultBox: {
    marginTop: 40,
    padding: 16,
    borderRadius: 12,
    width: '100%'
  },
  resultLabel: {
    fontSize: 12,
    marginBottom: 8
  },
  resultText: {
    fontSize: 14,
    lineHeight: 20
  }
})
