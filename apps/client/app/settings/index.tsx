import React from 'react'
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  TouchableOpacity,
  Alert
} from 'react-native'
import { useRouter } from 'expo-router'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useTranslation } from 'react-i18next'
import AsyncStorage from '@react-native-async-storage/async-storage'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { useAuth } from '@/contexts/AuthContext'

type AppColors = typeof Colors.light
type AppRouter = ReturnType<typeof useRouter>
type Translate = ReturnType<typeof useTranslation>['t']
type I18nInstance = ReturnType<typeof useTranslation>['i18n']
type AuthLogout = ReturnType<typeof useAuth>['logout']
type IconName = React.ComponentProps<typeof IconSymbol>['name']

function confirmLogout(logout: AuthLogout, router: AppRouter, t: Translate) {
  Alert.alert(t('settings.logout_confirm_title'), t('settings.logout_confirm_message'), [
    { text: t('common.cancel'), style: 'cancel' },
    {
      text: t('settings.logout_confirm'),
      style: 'destructive',
      onPress: async () => {
        await logout()
        router.back()
      }
    }
  ])
}

function applyLanguage(language: string, i18n: I18nInstance) {
  return async () => {
    await i18n.changeLanguage(language)
    await AsyncStorage.setItem('user-language', language)
  }
}

function changeAppLanguage(i18n: I18nInstance, t: Translate) {
  Alert.alert(t('settings.language_title'), '', [
    { text: t('settings.zh'), onPress: applyLanguage('zh', i18n) },
    { text: t('settings.en'), onPress: applyLanguage('en', i18n) },
    { text: t('common.cancel'), style: 'cancel' }
  ])
}

function useSettingsController() {
  const { t, i18n } = useTranslation()
  const router = useRouter()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const { isAuthenticated, logout } = useAuth()
  return {
    t,
    i18n,
    router,
    colors,
    isAuthenticated,
    handleBack: () => router.back(),
    handleLogout: () => confirmLogout(logout, router, t),
    changeLanguage: () => changeAppLanguage(i18n, t)
  }
}

type SettingsController = ReturnType<typeof useSettingsController>

interface SettingsViewProps extends SettingsController {}

function SettingsHeader({ colors, handleBack, t }: Pick<SettingsViewProps, 'colors' | 'handleBack' | 't'>) {
  return (
    <View style={[styles.header, { borderBottomColor: colors.border }]}>
      <TouchableOpacity
        style={styles.backBtn}
        onPress={handleBack}
        accessibilityRole="button"
        accessibilityLabel={t('auth.back')}
      >
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('settings.title')}</Text>
      <View style={styles.headerRight} />
    </View>
  )
}

interface MenuRowProps {
  icon: IconName
  color: string
  label: string
  colors: AppColors
  onPress?: () => void
  showBorder?: boolean
  right?: React.ReactNode
}

function MenuRow({ icon, color, label, colors, onPress, showBorder, right }: MenuRowProps) {
  const style = showBorder ? [styles.menuItem, { borderBottomColor: colors.border }] : styles.menuItem
  const content = (
    <>
      <IconSymbol name={icon} size={22} color={color} />
      <Text style={[styles.menuText, { color: colors.text }]}>{label}</Text>
      {right ?? (onPress ? <IconSymbol name="chevron.right" size={16} color={colors.textSecondary} /> : null)}
    </>
  )
  return onPress ? (
    <TouchableOpacity
      accessibilityRole="button"
      accessibilityLabel={label}
      style={style}
      onPress={onPress}
    >
      {content}
    </TouchableOpacity>
  ) : (
    <View style={style}>{content}</View>
  )
}

function ProfileMenuSection({ colors, router, t }: Pick<SettingsViewProps, 'colors' | 'router' | 't'>) {
  return (
    <View style={[styles.section, { backgroundColor: colors.card }]}>
      <MenuRow icon="person.fill" color="#4a90e2" label={t('settings.profile')} colors={colors} showBorder onPress={() => router.push('/userinfo')} />
      <MenuRow icon="mappin.and.ellipse" color="#5fcda2" label={t('settings.addresses')} colors={colors} showBorder onPress={() => router.push('/address/list')} />
      <MenuRow icon="person.badge.shield.checkmark" color="#FF6B35" label={t('settings.verification')} colors={colors} />
    </View>
  )
}

function LanguageRight({ i18n, colors }: Pick<SettingsViewProps, 'i18n' | 'colors'>) {
  return (
    <View style={styles.menuRight}>
      <Text style={[styles.menuHint, { color: colors.textSecondary }]}>
        {i18n.language === 'zh' ? '简体中文' : 'English'}
      </Text>
      <IconSymbol name="chevron.right" size={16} color={colors.textSecondary} />
    </View>
  )
}

function AboutRight({ colors, t }: Pick<SettingsViewProps, 'colors' | 't'>) {
  return (
    <View style={styles.menuRight}>
      <Text style={[styles.menuHint, { color: colors.textSecondary }]}>{t('settings.version')}</Text>
    </View>
  )
}

function SystemMenuSection({ colors, i18n, t, changeLanguage }: Pick<SettingsViewProps, 'colors' | 'i18n' | 't' | 'changeLanguage'>) {
  return (
    <View style={[styles.section, { backgroundColor: colors.card }]}>
      <MenuRow icon="globe" color="#4a90e2" label={t('settings.language')} colors={colors} showBorder onPress={changeLanguage} right={<LanguageRight i18n={i18n} colors={colors} />} />
      <MenuRow icon="info.circle.fill" color="#2196F3" label={t('settings.about')} colors={colors} right={<AboutRight colors={colors} t={t} />} />
    </View>
  )
}

function LogoutButton({ colors, isAuthenticated, handleLogout, t }: Pick<SettingsViewProps, 'colors' | 'isAuthenticated' | 'handleLogout' | 't'>) {
  if (!isAuthenticated) return null
  return (
    <TouchableOpacity
      accessibilityRole="button"
      accessibilityLabel={t('settings.logout')}
      style={[styles.logoutBtn, { backgroundColor: colors.card }]}
      onPress={handleLogout}
    >
      <Text style={styles.logoutText}>{t('settings.logout')}</Text>
    </TouchableOpacity>
  )
}

function SettingsView(props: SettingsViewProps) {
  const { colors, router, handleBack, t } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <SettingsHeader colors={colors} handleBack={handleBack} t={t} />
      <ScrollView showsVerticalScrollIndicator={false}>
        <ProfileMenuSection colors={colors} router={router} t={t} />
        <SystemMenuSection {...props} />
        <LogoutButton {...props} />
        <View style={styles.bottomSpacer} />
      </ScrollView>
    </SafeAreaView>
  )
}

export default function SettingsScreen() {
  const controller = useSettingsController()
  return <SettingsView {...controller} />
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 12,
    borderBottomWidth: StyleSheet.hairlineWidth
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
  section: {
    marginHorizontal: 16,
    marginTop: 16,
    borderRadius: 12,
    overflow: 'hidden'
  },
  menuItem: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 16,
    borderBottomWidth: StyleSheet.hairlineWidth
  },
  menuText: {
    flex: 1,
    fontSize: 15,
    marginLeft: 12
  },
  menuRight: {
    flexDirection: 'row',
    alignItems: 'center'
  },
  menuHint: {
    fontSize: 13,
    marginRight: 4
  },
  logoutBtn: {
    marginHorizontal: 16,
    marginTop: 24,
    padding: 16,
    borderRadius: 12,
    alignItems: 'center'
  },
  logoutText: {
    fontSize: 16,
    color: '#FF3B30',
    fontWeight: '500'
  },
  bottomSpacer: {
    height: 40
  }
})
