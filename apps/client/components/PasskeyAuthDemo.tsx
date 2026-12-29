import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Alert,
  Text,
  TextInput,
  View,
} from 'react-native'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { PasskeyActionButton } from '@/features/passkey/PasskeyActionButton'
import { passkeyStyles } from '@/features/passkey/passkey.styles'
import { PasskeyStatusNotice } from '@/features/passkey/PasskeyStatusNotice'
import { usePasskey } from '@/hooks/usePasskey'
import { FEATURE_PASSKEY_ENABLED } from '@/constants/Features'
import type { PasskeyStatus } from '@/features/passkey/passkey.types'

type Translate = ReturnType<typeof useTranslation>['t']

type Props = {
  userId?: number
  userName?: string
  onLoginSuccess?: (token: string) => void
}

function createRegisterHandler(
  inputName: string,
  registerPasskey: (name: string) => Promise<void>,
  t: Translate,
) {
  return async () => {
    const trimmedName = inputName.trim()

    if (!trimmedName) {
      Alert.alert(t('common.tip'), t('passkey.register_prompt'))
      return
    }

    await registerPasskey(trimmedName)
  }
}

function PasskeyDemoHeader({ colors }: { colors: typeof Colors.light }) {
  const { t } = useTranslation()

  return (
    <View style={passkeyStyles.header}>
      <View style={passkeyStyles.iconWrap}>
        <IconSymbol name="faceid" size={22} color="#fff" />
      </View>
      <Text style={[passkeyStyles.title, { color: colors.text }]}>{t('passkey.title')}</Text>
    </View>
  )
}

function RegisterActionButton({ status, onRegister }: { status: PasskeyStatus; onRegister: () => void }) {
  const { t } = useTranslation()

  return (
    <PasskeyActionButton
      label={t('passkey.register_button')}
      onPress={onRegister}
      status={status}
      idleIconName="plus.circle.fill"
      successLabel={t('passkey.register_button')}
      errorLabel={t('passkey.retry_button')}
      idleBackgroundColor="#4399fc"
    />
  )
}

function RegisterSection({ inputName, setInputName, status, onRegister, colors }: {
  inputName: string;
  setInputName: (name: string) => void;
  status: PasskeyStatus;
  onRegister: () => void;
  colors: typeof Colors.light;
}) {
  const { t } = useTranslation()

  return (
    <View style={passkeyStyles.section}>
      <Text style={[passkeyStyles.sectionLabel, { color: colors.textSecondary }]}>{t('passkey.register_section')}</Text>
      <TextInput
        style={[passkeyStyles.input, { color: colors.text, borderColor: colors.border, backgroundColor: colors.background }]}
        value={inputName}
        onChangeText={setInputName}
        placeholder={t('passkey.register_input_label')}
        accessibilityLabel={t('passkey.register_input_label')}
        placeholderTextColor={colors.textSecondary}
        editable={status !== 'loading'}
      />
      <RegisterActionButton status={status} onRegister={onRegister} />
    </View>
  )
}

function LoginSection({ status, onLogin, colors }: { status: PasskeyStatus; onLogin: () => void; colors: typeof Colors.light }) {
  const { t } = useTranslation()

  return (
    <View style={passkeyStyles.section}>
      <Text style={[passkeyStyles.sectionLabel, { color: colors.textSecondary }]}>{t('passkey.login_section')}</Text>
      <PasskeyActionButton
        label={t('passkey.login_button')}
        onPress={onLogin}
        status={status}
        idleIconName="faceid"
        successLabel={t('passkey.beta_success_label')}
        errorLabel={t('passkey.beta_retry_label')}
        idleBackgroundColor="#fa436a"
      />
    </View>
  )
}

function RegisterArea({ userId, inputName, setInputName, status, onRegister, colors }: {
  userId?: number;
  inputName: string;
  setInputName: (name: string) => void;
  status: PasskeyStatus;
  onRegister: () => void;
  colors: typeof Colors.light;
}) {
  if (userId === undefined) return null
  return (
    <>
      <RegisterSection inputName={inputName} setInputName={setInputName} status={status} onRegister={onRegister} colors={colors} />
      <View style={[passkeyStyles.divider, { backgroundColor: colors.border }]} />
    </>
  )
}

function PasskeyDemoCard({ userId, inputName, setInputName, status, errorMessage, token, onRegister, onLogin, onReset }: {
  userId?: number;
  inputName: string;
  setInputName: (name: string) => void;
  status: PasskeyStatus;
  errorMessage: string | null;
  token: string | null;
  onRegister: () => void;
  onLogin: () => void;
  onReset: () => void;
}) {
  const { t } = useTranslation()
  const colors = Colors[useColorScheme() ?? 'light']

  return (
    <View style={[passkeyStyles.card, { backgroundColor: colors.card }]}>
      <PasskeyDemoHeader colors={colors} />
      <Text style={[passkeyStyles.description, { color: colors.textSecondary }]}>{t('passkey.description')}</Text>
      <RegisterArea userId={userId} inputName={inputName} setInputName={setInputName} status={status} onRegister={onRegister} colors={colors} />
      <LoginSection status={status} onLogin={onLogin} colors={colors} />
      <PasskeyStatusNotice
        status={status}
        token={token}
        errorMessage={errorMessage}
        onReset={onReset}
      />
    </View>
  )
}

function useSyncInputName(userName: string | undefined, setInputName: (name: string) => void) {
  useEffect(() => {
    setInputName(userName ?? '')
  }, [userName])
}

function useLoginSuccessNotification(
  onLoginSuccess: Props['onLoginSuccess'],
  status: ReturnType<typeof usePasskey>['status'],
  token: string | null,
) {
  useEffect(() => {
    if (status !== 'success' || !token || !onLoginSuccess) {
      return
    }
    onLoginSuccess(token)
  }, [onLoginSuccess, status, token])
}

function usePasskeyDemoState(userId: number | undefined, userName: string | undefined, onLoginSuccess: Props['onLoginSuccess']) {
  const { t } = useTranslation()

  const [inputName, setInputName] = useState(userName ?? '')
  const { status, errorMessage, token, registerPasskey, loginWithPasskey, reset } = usePasskey(userId)
  useSyncInputName(userName, setInputName)
  useLoginSuccessNotification(onLoginSuccess, status, token)
  const handleRegister = createRegisterHandler(inputName, registerPasskey, t)
  const handleLogin = () => loginWithPasskey()
  return {
    userId, inputName, setInputName, status, errorMessage, token,
    onRegister: handleRegister, onLogin: handleLogin, onReset: reset,
  }
}

export default function PasskeyAuthDemo({ userId, userName, onLoginSuccess }: Props) {
  const passkeyFeatureEnabled = FEATURE_PASSKEY_ENABLED
  const cardProps = usePasskeyDemoState(userId, userName, onLoginSuccess)
  if (!passkeyFeatureEnabled) return null
  return <PasskeyDemoCard {...cardProps} />
}
