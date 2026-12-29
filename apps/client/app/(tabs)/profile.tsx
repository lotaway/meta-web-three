import React, { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import AsyncStorage from '@react-native-async-storage/async-storage'
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  Alert,
  ActivityIndicator,
} from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useRouter } from 'expo-router'
import type { Href } from 'expo-router'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { useAuth } from '@/contexts/AuthContext'
import PasskeyAuthDemo from '@/components/PasskeyAuthDemo'
import { FEATURE_PASSKEY_ENABLED } from '@/constants/Features'
import { userApi, notificationApi, couponApi } from '@/api/generated'
import ProfileHeader from '@/components/profile/ProfileHeader'
import UserStatsSection from '@/components/profile/UserStatsSection'
import OrderQuickLinksSection from '@/components/profile/OrderQuickLinksSection'
import ProfileMenuCell from '@/components/profile/ProfileMenuCell'

interface MallUserAccount {
  id?: number
  nickname: string
  avatar?: string
  integration: number
  growth: number
  couponCount: number | null
}

function requireAuth(authenticated: boolean, router: AppRouter, callback: () => void) {
  if (!authenticated) {
    router.push('/auth/login')
    return
  }
  callback()
}

type Translate = (key: string) => string
type AppRouter = ReturnType<typeof useRouter>
type AppColors = typeof Colors.light
type UserInfo = NonNullable<Awaited<ReturnType<typeof userApi.info>>['data']> & { integration?: number; growth?: number }

function buildGuestUser(t: Translate): MallUserAccount {
  return {
    nickname: t('profile.nickname_guest'),
    integration: 0,
    growth: 0,
    couponCount: 0,
  }
}

function buildAuthenticatedUser(user: UserInfo, t: Translate, couponCount: number | null): MallUserAccount {
  return {
    id: user.id,
    nickname: user.nickname || user.username || t('profile.nickname_guest'),
    avatar: user.avatar ?? undefined,
    integration: user.integration ?? 0,
    growth: user.growth ?? 0,
    couponCount,
  }
}

async function loadUnreadCount(userId: number): Promise<number | null> {
  try {
    const response = await notificationApi.getUnreadCount({ xUserId: userId })
    return response.data ?? 0
  } catch (error: unknown) {
    console.error('Failed to load unread count:', error)
    return null
  }
}

async function loadCouponCount(): Promise<number | null> {
  try {
    const response = await couponApi.listCoupons({})
    return response.data?.length ?? 0
  } catch (error: unknown) {
    console.error('Failed to load coupon count:', error)
    return null
  }
}

interface ProfileLoaderSetters {
  setCurrentUser: (user: MallUserAccount) => void
  setIsLoading: (loading: boolean) => void
  setUnreadNotifications: (count: number | null) => void
  isCurrent: () => boolean
}

async function loadAuthenticatedProfile(userId: number, t: Translate, setters: ProfileLoaderSetters) {
  const response = await userApi.info({ xUserId: userId })
  if (!setters.isCurrent()) return
  if (!response.data) {
    setters.setCurrentUser(buildGuestUser(t))
    return
  }
  const [unreadNotifications, couponCount] = await Promise.all([
    loadUnreadCount(userId),
    loadCouponCount()
  ])
  if (!setters.isCurrent()) return
  setters.setCurrentUser(buildAuthenticatedUser(response.data, t, couponCount))
  setters.setUnreadNotifications(unreadNotifications)
}

interface ProfileLoadContext {
  isAuthenticated: boolean
  userId: number | null | undefined
  t: Translate
  setters: ProfileLoaderSetters
}

async function loadProfileData({ isAuthenticated, userId, t, setters }: ProfileLoadContext) {
  if (!setters.isCurrent()) return
  setters.setIsLoading(true)
  try {
    if (isAuthenticated && userId) await loadAuthenticatedProfile(userId, t, setters)
    else setters.setCurrentUser(buildGuestUser(t))
  } catch (error: unknown) {
    if (!setters.isCurrent()) return
    console.error('Failed to load user profile:', error)
    setters.setCurrentUser(buildGuestUser(t))
    Alert.alert(t('common.error'), t('profile.load_failed'))
  } finally {
    if (setters.isCurrent()) setters.setIsLoading(false)
  }
}

function useProfileState() {
  const [isLoading, setIsLoading] = useState(true)
  const [currentUser, setCurrentUser] = useState<MallUserAccount | null>(null)
  const [unreadNotifications, setUnreadNotifications] = useState<number | null>(0)
  return { isLoading, setIsLoading, currentUser, setCurrentUser, unreadNotifications, setUnreadNotifications }
}

type ProfileState = ReturnType<typeof useProfileState>

function useProfileLoader(isAuthenticated: boolean, userId: number | null | undefined, t: Translate, state: ProfileState) {
  const requestIdRef = useRef(0)
  useEffect(() => {
    const requestId = ++requestIdRef.current
    void loadProfileData({
      isAuthenticated, userId, t,
      setters: { setCurrentUser: state.setCurrentUser, setIsLoading: state.setIsLoading, setUnreadNotifications: state.setUnreadNotifications, isCurrent: () => requestId === requestIdRef.current }
    })
    return () => { requestIdRef.current += 1 }
  }, [isAuthenticated, userId, t])
}

function useProfileData(isAuthenticated: boolean, userId: number | null | undefined, t: Translate) {
  const state = useProfileState()
  useProfileLoader(isAuthenticated, userId, t, state)
  return { isLoading: state.isLoading, currentUser: state.currentUser, unreadNotifications: state.unreadNotifications }
}

function buildLanguageAction(i18n: { changeLanguage: (language: string) => Promise<unknown> }, language: string, label: string) {
  return {
    text: label,
    onPress: async () => {
      await i18n.changeLanguage(language)
      await AsyncStorage.setItem('user-language', language)
    },
  }
}

function buildLanguageActions(i18n: { changeLanguage: (language: string) => Promise<unknown> }, t: Translate) {
  return [
    buildLanguageAction(i18n, 'zh', t('settings.zh')),
    buildLanguageAction(i18n, 'en', t('settings.en')),
    { text: t('common.cancel'), style: 'cancel' as const },
  ]
}

function createPasskeyLoginSuccessHandler(
  userId: number | null | undefined,
  login: (token: string, userId: number) => Promise<void>,
  refreshUser: () => Promise<void>,
  t: Translate,
) {
  return async (token: string) => {
    if (userId) {
      await login(token, userId)
      await refreshUser()
      Alert.alert(t('profile.passkey_login_success'), t('profile.passkey_token_saved'))
    }
  }
}

function createAuthNavigation(authenticated: boolean, router: AppRouter, path: Href) {
  return () => requireAuth(authenticated, router, () => router.push(path))
}

function PasskeyLoginSection({ userId, userName, onLoginSuccess }: {
  userId: number | undefined;
  userName: string | undefined;
  onLoginSuccess: (token: string) => Promise<void>;
}) {
  if (!FEATURE_PASSKEY_ENABLED) return null
  return (
    <PasskeyAuthDemo
      userId={userId}
      userName={userName}
      onLoginSuccess={onLoginSuccess}
    />
  )
}

interface ProfileMenuSectionProps {
  isAuthenticated: boolean
  router: AppRouter
  unreadNotifications: number
  onLanguagePress: () => void
  t: Translate
}

function MainMenuCells({ isAuthenticated, router, unreadNotifications, onLanguagePress, t }: ProfileMenuSectionProps) {
  const go = (path: string) => createAuthNavigation(isAuthenticated, router, path)
  return (
    <>
      <ProfileMenuCell icon="bell.fill" title={t('profile.menu.notification')} color="#FF6B35" onPress={go('/notifications')} badge={unreadNotifications > 0 ? unreadNotifications : undefined} badgeAccessibilityLabel={unreadNotifications > 0 ? t('notifications.unread_count_accessibility', { count: unreadNotifications }) : undefined} />
      <ProfileMenuCell icon="wallet.pass.fill" title={t('profile.menu.wallet')} color="#FFB300" onPress={go('/wallet')} />
      <ProfileMenuCell icon="ticket.fill" title={t('profile.menu.coupon')} color="#FF3B30" onPress={go('/coupons')} />
      <ProfileMenuCell icon="mappin.and.ellipse" title={t('profile.menu.address')} color="#5fcda2" onPress={go('/address/list')} />
      <ProfileMenuCell icon="clock.fill" title={t('profile.menu.history')} color="#e07472" />
      <ProfileMenuCell icon="star.fill" title={t('profile.menu.following')} color="#5fcda2" />
      <ProfileMenuCell icon="heart.fill" title={t('profile.menu.favorite')} color="#54b4ef" onPress={go('/favorites')} />
      <ProfileMenuCell icon="star.bubble.fill" title={t('profile.menu.comment')} color="#ee883b" />
      <ProfileMenuCell icon="globe" title={t('profile.menu.language')} color="#4a90e2" onPress={onLanguagePress} />
    </>
  )
}

function PasskeyAndSettingsCells({ router, t }: { router: AppRouter; t: Translate }) {
  return (
    <>
      {FEATURE_PASSKEY_ENABLED && (
        <ProfileMenuCell
          icon="faceid"
          title={t('profile.passkey_security')}
          color="#fa436a"
          onPress={() => router.push('/passkey-demo')}
        />
      )}
      <ProfileMenuCell icon="gearshape.fill" title={t('profile.menu.settings')} color="#e07472" showBorder={false} onPress={() => router.push('/settings')} />
    </>
  )
}

function ProfileMenuSection({ colors, ...props }: ProfileMenuSectionProps & { colors: AppColors }) {
  return (
    <View style={[styles.menuSection, { backgroundColor: colors.card }]}>
      <MainMenuCells {...props} />
      <PasskeyAndSettingsCells router={props.router} t={props.t} />
    </View>
  )
}

interface ProfileLoadedContentProps extends ProfileMenuSectionProps {
  currentUser: MallUserAccount
  colors: AppColors
  userId: number | null | undefined
  onPasskeyLoginSuccess: (token: string) => Promise<void>
}

type ProfileIdentityProps = Pick<ProfileLoadedContentProps, 'currentUser' | 'colors' | 'isAuthenticated' | 'userId' | 'onPasskeyLoginSuccess'>
type ProfileLinksProps = Pick<ProfileLoadedContentProps, 'colors' | 'isAuthenticated' | 'router' | 'unreadNotifications' | 'onLanguagePress' | 't'>

function ProfileIdentitySections({ currentUser, colors, isAuthenticated, userId, onPasskeyLoginSuccess }: ProfileIdentityProps) {
  return (
    <>
      <ProfileHeader user={currentUser} />
      <UserStatsSection user={currentUser} colors={colors} />
      <PasskeyLoginSection
        userId={isAuthenticated && typeof userId === 'number' ? userId : undefined}
        userName={currentUser?.nickname}
        onLoginSuccess={onPasskeyLoginSuccess}
      />
    </>
  )
}

function ProfileLinksSections({ colors, isAuthenticated, router, unreadNotifications, onLanguagePress, t }: ProfileLinksProps) {
  return (
    <>
      <OrderQuickLinksSection colors={colors} isAuthenticated={isAuthenticated} router={router} />
      <ProfileMenuSection
        colors={colors}
        isAuthenticated={isAuthenticated}
        router={router}
        unreadNotifications={unreadNotifications}
        onLanguagePress={onLanguagePress}
        t={t}
      />
    </>
  )
}

function ProfileLoadedContent(props: ProfileLoadedContentProps) {
  return (
    <>
      <ProfileIdentitySections {...props} />
      <ProfileLinksSections {...props} />
    </>
  )
}

function LoadingView({ color }: { color: string }) {
  return (
    <View style={styles.loadingContainer}>
      <ActivityIndicator size="large" color={color} />
    </View>
  )
}

function ProfileScreenView({ colors, isLoading, currentUser, ...contentProps }: {
  colors: AppColors;
  isLoading: boolean;
  currentUser: MallUserAccount | null;
} & Omit<ProfileLoadedContentProps, 'currentUser'>) {
  const loadedUser = currentUser ?? buildGuestUser(contentProps.t)
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <ScrollView showsVerticalScrollIndicator={false}>
        {isLoading ? (
          <LoadingView color={colors.primary} />
        ) : (
          <ProfileLoadedContent colors={colors} currentUser={loadedUser} {...contentProps} />
        )}
        <View style={styles.bottomSpacer} />
      </ScrollView>
    </SafeAreaView>
  )
}

export default function ProfileScreen() {
  const { t, i18n } = useTranslation()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const router = useRouter()
  const { isAuthenticated, userId, login, refreshUser } = useAuth()
  const { isLoading, currentUser, unreadNotifications } = useProfileData(isAuthenticated, userId, t)
  const changeLanguage = () => {
    Alert.alert(t('settings.language_title'), '', buildLanguageActions(i18n, t))
  }
  const handlePasskeyLoginSuccess = createPasskeyLoginSuccessHandler(userId, login, refreshUser, t)
  const viewProps = { colors, isLoading, currentUser, isAuthenticated, userId, router, unreadNotifications, onLanguagePress: changeLanguage, onPasskeyLoginSuccess: handlePasskeyLoginSuccess, t }
  return <ProfileScreenView {...viewProps} />
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
  },
  loadingContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    paddingTop: 100,
  },
  menuSection: {
    marginHorizontal: 15,
    marginTop: 15,
    borderRadius: 8,
    paddingVertical: 5,
  },
  bottomSpacer: {
    height: 40,
  },
})
