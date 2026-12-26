import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  ScrollView,
} from 'react-native'
import { Link } from 'expo-router'
import { SafeAreaView } from 'react-native-safe-area-context'
import { Colors } from '@/constants/Colors'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { styles } from './login.styles'
import { useLoginActions, useLoginAuth, useLoginState, type LoginViewProps } from './login.controller'

function AuthHeader({ colors, t, onBack }: LoginViewProps) {
  return (
    <View style={styles.header}>
      <TouchableOpacity
        style={styles.backBtn}
        onPress={onBack}
        accessibilityRole="button"
        accessibilityLabel={t('auth.back')}
      >
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.title, { color: colors.text }]}>
        {t('auth.login_title')}
      </Text>
    </View>
  )
}

function TabButton({ label, isActive, colors, onPress }: {
  label: string; isActive: boolean; colors: typeof Colors.light; onPress: () => void
}) {
  return (
    <TouchableOpacity
      style={[styles.tab, isActive && { borderBottomColor: colors.primary }]}
      onPress={onPress}
      accessibilityRole="tab"
      accessibilityLabel={label}
      accessibilityState={{ selected: isActive }}
    >
      <Text style={[styles.tabText, { color: isActive ? colors.primary : colors.textSecondary }]}>
        {label}
      </Text>
    </TouchableOpacity>
  )
}

function LoginTabs({ colors, loginType, setLoginType, t }: LoginViewProps) {
  return (
    <View style={styles.tabContainer}>
      <TabButton
        label={t('auth.login_phone')}
        isActive={loginType === 'phone'}
        colors={colors}
        onPress={() => setLoginType('phone')}
      />
      <TabButton
        label={t('auth.login_password')}
        isActive={loginType === 'password'}
        colors={colors}
        onPress={() => setLoginType('password')}
      />
    </View>
  )
}

function PhoneNumberField({ colors, phone, setPhone, t }: LoginViewProps) {
  return (
    <View style={styles.field}>
      <Text style={[styles.label, { color: colors.textSecondary }]}>
        {t('auth.phone_number')}
      </Text>
      <TextInput
        style={[styles.input, { color: colors.text, borderColor: colors.border }]}
        placeholder={t('auth.phone_placeholder')}
        placeholderTextColor={colors.textSecondary}
        value={phone}
        onChangeText={setPhone}
        keyboardType="phone-pad"
        maxLength={11}
        accessibilityLabel={t('auth.phone_number')}
      />
    </View>
  )
}

function CodeSendButton({ colors, countdown, loading, onSendCode, t }: LoginViewProps) {
  return (
    <TouchableOpacity
      style={[styles.codeBtn, { backgroundColor: countdown > 0 ? colors.border : colors.primary }]}
      onPress={onSendCode}
      disabled={countdown > 0 || loading}
      accessibilityRole="button"
      accessibilityLabel={t('auth.code_send')}
      accessibilityState={{ disabled: countdown > 0 || loading }}
    >
      <Text style={styles.codeBtnText}>
        {countdown > 0 ? `${countdown}s` : t('auth.code_send')}
      </Text>
    </TouchableOpacity>
  )
}

function CodeInput({ colors, verificationCode, setVerificationCode, t }: LoginViewProps) {
  return (
    <TextInput
      style={[styles.codeInput, { color: colors.text, borderColor: colors.border }]}
      placeholder={t('auth.code_placeholder')}
      placeholderTextColor={colors.textSecondary}
      value={verificationCode}
      onChangeText={setVerificationCode}
      keyboardType="number-pad"
      maxLength={6}
      accessibilityLabel={t('auth.verification_code')}
    />
  )
}

function VerificationCodeField(props: LoginViewProps) {
  const { colors, t } = props
  return (
    <View style={styles.field}>
      <Text style={[styles.label, { color: colors.textSecondary }]}>
        {t('auth.verification_code')}
      </Text>
      <View style={styles.codeRow}>
        <CodeInput {...props} />
        <CodeSendButton {...props} />
      </View>
    </View>
  )
}

function PhoneLoginFields(props: LoginViewProps) {
  return (
    <View style={styles.fields}>
      <PhoneNumberField {...props} />
      <VerificationCodeField {...props} />
    </View>
  )
}

function UsernameField({ colors, username, setUsername, t }: LoginViewProps) {
  return (
    <View style={styles.field}>
      <Text style={[styles.label, { color: colors.textSecondary }]}>
        {t('auth.username')}
      </Text>
      <TextInput
        style={[styles.input, { color: colors.text, borderColor: colors.border }]}
        placeholder={t('auth.username_placeholder')}
        placeholderTextColor={colors.textSecondary}
        value={username}
        onChangeText={setUsername}
        autoCapitalize="none"
        accessibilityLabel={t('auth.username')}
      />
    </View>
  )
}

function PasswordField({ colors, password, setPassword, t }: LoginViewProps) {
  return (
    <View style={styles.field}>
      <Text style={[styles.label, { color: colors.textSecondary }]}>
        {t('auth.password')}
      </Text>
      <TextInput
        style={[styles.input, { color: colors.text, borderColor: colors.border }]}
        placeholder={t('auth.password_placeholder')}
        placeholderTextColor={colors.textSecondary}
        value={password}
        onChangeText={setPassword}
        secureTextEntry
        autoCapitalize="none"
        accessibilityLabel={t('auth.password')}
      />
    </View>
  )
}

function ForgotPasswordLink({ colors, onForgotPassword, t }: LoginViewProps) {
  return (
    <TouchableOpacity
      style={styles.forgotLink}
      onPress={onForgotPassword}
      accessibilityRole="button"
      accessibilityLabel={t('auth.forgot_password')}
    >
      <Text style={[styles.forgotText, { color: colors.primary }]}>
        {t('auth.forgot_password')}
      </Text>
    </TouchableOpacity>
  )
}

function PasswordLoginFields(props: LoginViewProps) {
  return (
    <View style={styles.fields}>
      <UsernameField {...props} />
      <PasswordField {...props} />
      <ForgotPasswordLink {...props} />
    </View>
  )
}

function LoginSubmitButton({ colors, loading, onLogin, t }: LoginViewProps) {
  return (
    <TouchableOpacity
      style={[styles.loginBtn, { backgroundColor: colors.primary }]}
      onPress={onLogin}
      disabled={loading}
      accessibilityRole="button"
      accessibilityLabel={t('auth.login_btn')}
      accessibilityState={{ disabled: loading, busy: loading }}
    >
      {loading ? (
        <ActivityIndicator color="#fff" />
      ) : (
        <Text style={styles.loginBtnText}>{t('auth.login_btn')}</Text>
      )}
    </TouchableOpacity>
  )
}

function LoginDivider({ colors, t }: LoginViewProps) {
  return (
    <View style={styles.divider}>
      <View style={[styles.line, { backgroundColor: colors.border }]} />
      <Text style={[styles.dividerText, { color: colors.textSecondary }]}>
        {t('auth.or_login_with')}
      </Text>
      <View style={[styles.line, { backgroundColor: colors.border }]} />
    </View>
  )
}

function SocialLoginButtons({ colors, t }: LoginViewProps) {
  return (
    <View style={styles.socialRow}>
      <View style={[styles.socialBtn, { borderColor: colors.border }]} accessible accessibilityRole="image" accessibilityLabel={t('auth.wechat_login')}>
        <IconSymbol name={'logo.wechat' as any} size={24} color="#07C160" />
      </View>
      <View style={[styles.socialBtn, { borderColor: colors.border }]} accessible accessibilityRole="image" accessibilityLabel={t('auth.apple_login')}>
        <IconSymbol name={'logo.apple' as any} size={24} color="#000" />
      </View>
    </View>
  )
}

function LoginFooter({ colors, t }: LoginViewProps) {
  return (
    <View style={styles.footer}>
      <Text style={[styles.footerText, { color: colors.textSecondary }]}>
        {t('auth.no_account')}
      </Text>
      <Link href="/auth/register" asChild>
        <TouchableOpacity accessibilityRole="link" accessibilityLabel={t('auth.register_now')}>
          <Text style={[styles.registerLink, { color: colors.primary }]}>
            {t('auth.register_now')}
          </Text>
        </TouchableOpacity>
      </Link>
    </View>
  )
}

function LoginForm(props: LoginViewProps) {
  const { loginType } = props
  return (
    <View style={styles.form}>
      <LoginTabs {...props} />
      {loginType === 'phone' ? (
        <PhoneLoginFields {...props} />
      ) : (
        <PasswordLoginFields {...props} />
      )}
      <LoginSubmitButton {...props} />
      <LoginDivider {...props} />
      <SocialLoginButtons {...props} />
      <LoginFooter {...props} />
    </View>
  )
}

function LoginView(props: LoginViewProps) {
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: props.colors.background }]}>
      <KeyboardAvoidingView
        behavior={Platform.OS === 'ios' ? 'padding' : 'height'}
        style={styles.keyboardView}
      >
        <ScrollView contentContainerStyle={styles.scrollContent}>
          <AuthHeader {...props} />
          <LoginForm {...props} />
        </ScrollView>
      </KeyboardAvoidingView>
    </SafeAreaView>
  )
}

export default function LoginScreen() {
  const { t, router, colors, auth } = useLoginAuth()
  const state = useLoginState()
  const actions = useLoginActions(auth, state, t, router)
  return <LoginView t={t} colors={colors} {...state} {...actions} />
}

