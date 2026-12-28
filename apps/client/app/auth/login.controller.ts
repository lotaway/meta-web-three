import React, { useState } from 'react'
import { Alert } from 'react-native'
import { useRouter } from 'expo-router'
import { useTranslation } from 'react-i18next'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { useAuth } from '@/contexts/AuthContext'

type Translate = ReturnType<typeof useTranslation>['t']
type AppRouter = ReturnType<typeof useRouter>
type AuthContextValue = ReturnType<typeof useAuth>
type LoginType = 'phone' | 'password'
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>
type SetCountdown = React.Dispatch<React.SetStateAction<number>>

interface LoginCredentials {
  loginType: LoginType
  phone: string
  verificationCode: string
  username: string
  password: string
}

export interface LoginViewProps {
  t: Translate
  colors: typeof Colors.light
  loginType: LoginType
  setLoginType: React.Dispatch<React.SetStateAction<LoginType>>
  phone: string
  setPhone: React.Dispatch<React.SetStateAction<string>>
  verificationCode: string
  setVerificationCode: React.Dispatch<React.SetStateAction<string>>
  username: string
  setUsername: React.Dispatch<React.SetStateAction<string>>
  password: string
  setPassword: React.Dispatch<React.SetStateAction<string>>
  countdown: number
  loading: boolean
  onSendCode: () => void
  onLogin: () => void
  onBack: () => void
  onForgotPassword: () => void
}

interface LoginState {
  loginType: LoginType
  setLoginType: React.Dispatch<React.SetStateAction<LoginType>>
  phone: string
  setPhone: React.Dispatch<React.SetStateAction<string>>
  verificationCode: string
  setVerificationCode: React.Dispatch<React.SetStateAction<string>>
  username: string
  setUsername: React.Dispatch<React.SetStateAction<string>>
  password: string
  setPassword: React.Dispatch<React.SetStateAction<string>>
  loading: boolean
  setLoading: SetBoolean
  countdown: number
  setCountdown: SetCountdown
}

function isPhoneValid(phone: string): boolean {
  return !!phone && phone.length >= 11
}

function startCodeCountdown(setCountdown: SetCountdown) {
  setCountdown(60)
  const timer = setInterval(() => {
    setCountdown(prev => {
      if (prev <= 1) {
        clearInterval(timer)
        return 0
      }
      return prev - 1
    })
  }, 1000)
}

function getPhoneLoginError(credentials: LoginCredentials, t: Translate): string | null {
  if (!isPhoneValid(credentials.phone)) {
    return t('auth.phone_invalid')
  }
  if (!credentials.verificationCode || credentials.verificationCode.length < 4) {
    return t('auth.code_invalid')
  }
  return null
}

function getPasswordLoginError(credentials: LoginCredentials, t: Translate): string | null {
  if (!credentials.username) {
    return t('auth.username_required')
  }
  if (!credentials.password || credentials.password.length < 6) {
    return t('auth.password_invalid')
  }
  return null
}

function getLoginValidationError(credentials: LoginCredentials, t: Translate): string | null {
  return credentials.loginType === 'phone'
    ? getPhoneLoginError(credentials, t)
    : getPasswordLoginError(credentials, t)
}

function showLoginSuccess(t: Translate, router: AppRouter) {
  Alert.alert(t('auth.success'), t('auth.login_success'), [
    { text: 'OK', onPress: () => router.replace('/(tabs)') }
  ])
}

async function runLogin(credentials: LoginCredentials, t: Translate, router: AppRouter, auth: AuthContextValue, setLoading: SetBoolean): Promise<void> {
  setLoading(true)
  try {
    if (credentials.loginType === 'phone') {
      await auth.loginWithPhone(credentials.phone, credentials.verificationCode)
    } else {
      await auth.loginWithSso(credentials.username, credentials.password)
    }
    showLoginSuccess(t, router)
  } catch (error: unknown) {
    Alert.alert(t('auth.error'), error instanceof Error ? error.message : t('auth.login_failed'))
  } finally {
    setLoading(false)
  }
}

async function requestAuthCode(
  phone: string,
  t: Translate,
  auth: AuthContextValue,
  setCountdown: SetCountdown
): Promise<void> {
  await auth.getAuthCode(phone)
  startCodeCountdown(setCountdown)
  Alert.alert(t('auth.success'), t('auth.code_sent'))
}

async function sendLoginCode(
  phone: string,
  t: Translate,
  auth: AuthContextValue,
  setLoading: SetBoolean,
  setCountdown: SetCountdown
): Promise<void> {
  if (!isPhoneValid(phone)) {
    Alert.alert(t('auth.error'), t('auth.phone_invalid'))
    return
  }
  setLoading(true)
  try {
    await requestAuthCode(phone, t, auth, setCountdown)
  } catch (error) {
    Alert.alert(t('auth.error'), t('auth.code_send_failed'))
  } finally {
    setLoading(false)
  }
}

export function useLoginAuth() {
  const { t } = useTranslation()
  const router = useRouter()
  const colors = Colors[useColorScheme() ?? 'light']
  const auth = useAuth()
  return { t, router, colors, auth }
}

export function useLoginState(): LoginState {
  const [loginType, setLoginType] = useState<LoginType>('phone')
  const [phone, setPhone] = useState('')
  const [verificationCode, setVerificationCode] = useState('')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [loading, setLoading] = useState(false)
  const [countdown, setCountdown] = useState(0)
  return {
    loginType, setLoginType, phone, setPhone, verificationCode, setVerificationCode,
    username, setUsername, password, setPassword, loading, setLoading, countdown, setCountdown,
  }
}

function submitLogin(
  credentials: LoginCredentials,
  t: Translate,
  router: AppRouter,
  auth: AuthContextValue,
  setLoading: SetBoolean
) {
  const error = getLoginValidationError(credentials, t)
  if (error) {
    Alert.alert(t('auth.error'), error)
    return
  }
  return runLogin(credentials, t, router, auth, setLoading)
}

export function useLoginActions(
  auth: AuthContextValue,
  state: LoginState,
  t: Translate,
  router: AppRouter
) {
  const { phone, verificationCode, username, password, loginType, setLoading, setCountdown } = state
  const credentials = { loginType, phone, verificationCode, username, password }
  const onSendCode = () => sendLoginCode(phone, t, auth, setLoading, setCountdown)
  const onLogin = () => submitLogin(credentials, t, router, auth, setLoading)
  const onBack = () => router.back()
  const onForgotPassword = () => router.push('/auth/forgot-password')
  return { onSendCode, onLogin, onBack, onForgotPassword }
}

