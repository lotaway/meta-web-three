import { useState } from 'react'
import type { ComponentProps } from 'react'
import {
  Alert,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'
import PasskeyAuthBeta from '@/components/PasskeyAuthBeta'
import PasskeyAuthDemo from '@/components/PasskeyAuthDemo'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { Colors } from '@/constants/Colors'
import { FEATURE_PASSKEY_ENABLED } from '@/constants/Features'
import { useColorScheme } from '@/hooks/useColorScheme'
import { useAuth } from '@/contexts/AuthContext'
import { useTranslation } from 'react-i18next'

type IconName = ComponentProps<typeof IconSymbol>['name']
type AppColors = typeof Colors.light
type Translate = ReturnType<typeof useTranslation>['t']

function getPasskeyFlowSteps(t: Translate): { step: string; icon: IconName; color: string; description: string }[] {
  return [
    {
      step: t('passkeyDemo.register'),
      icon: 'plus.circle.fill',
      color: '#4399fc',
      description: t('passkeyDemo.registerFlow'),
    },
    {
      step: t('passkeyDemo.login'),
      icon: 'faceid',
      color: '#fa436a',
      description: t('passkeyDemo.loginFlow'),
    },
  ]
}

function PasskeyDisabledState({
  backgroundColor,
  titleColor,
  descriptionColor,
  iconColor,
}: {
  backgroundColor: string
  titleColor: string
  descriptionColor: string
  iconColor: string
}) {
  const { t } = useTranslation()
  return (
    <SafeAreaView style={[styles.safe, { backgroundColor }]}>
      <View style={styles.disabledWrap}>
        <IconSymbol name="lock.slash.fill" size={48} color={iconColor} />
        <Text style={[styles.disabledTitle, { color: titleColor }]}>{t('passkeyDemo.disabledTitle')}</Text>
        <Text style={[styles.disabledDesc, { color: descriptionColor }]}>
          {t('passkeyDemo.disabledDescription', { setting: 'EXPO_PUBLIC_PASSKEY_ENABLED=true' })}
        </Text>
      </View>
    </SafeAreaView>
  )
}

function PasskeyFlowStep({ step, icon, color, description, titleColor, descriptionColor }: {
  step: string
  icon: IconName
  color: string
  description: string
  titleColor: string
  descriptionColor: string
}) {
  return (
    <View style={styles.stepRow}>
      <View style={[styles.stepIcon, { backgroundColor: color }]}>
        <IconSymbol name={icon} size={14} color="#fff" />
      </View>
      <View style={styles.stepContent}>
        <Text style={[styles.stepTitle, { color: titleColor }]}>{step}</Text>
        <Text style={[styles.stepDesc, { color: descriptionColor }]}>{description}</Text>
      </View>
    </View>
  )
}

function PasskeyFlowCard({
  cardBackgroundColor,
  titleColor,
  descriptionColor,
}: {
  cardBackgroundColor: string
  titleColor: string
  descriptionColor: string
}) {
  const { t } = useTranslation()
  return (
    <View style={[styles.infoCard, { backgroundColor: cardBackgroundColor }]}>
      <Text style={[styles.infoTitle, { color: titleColor }]}>{t('passkeyDemo.flowTitle')}</Text>
      {getPasskeyFlowSteps(t).map((item) => (
        <PasskeyFlowStep
          key={item.step}
          step={item.step}
          icon={item.icon}
          color={item.color}
          description={item.description}
          titleColor={titleColor}
          descriptionColor={descriptionColor}
        />
      ))}
    </View>
  )
}

function PasskeyPageHeader({ titleColor, subtitleColor }: {
  titleColor: string
  subtitleColor: string
}) {
  const { t } = useTranslation()
  return (
    <View style={styles.pageHeader}>
      <View style={styles.headerIcon}>
        <IconSymbol name="lock.shield.fill" size={28} color="#fff" />
      </View>
      <View style={styles.headerText}>
        <Text style={[styles.pageTitle, { color: titleColor }]}>
          {t('passkeyDemo.title')}
        </Text>
        <Text style={[styles.pageSubtitle, { color: subtitleColor }]}>
          {t('passkeyDemo.subtitle')}
        </Text>
      </View>
    </View>
  )
}

function TokenCard({ token }: { token: string }) {
  const { t } = useTranslation()
  return (
    <View style={styles.tokenCard}>
      <Text style={styles.tokenLabel}>{t('passkeyDemo.tokenLabel')}</Text>
      <Text style={styles.tokenValue} numberOfLines={2}>
        {token.slice(0, 60)}…
      </Text>
    </View>
  )
}

function FullExampleSection({ colors, lastToken, onLoginSuccess, userId, userName }: {
  colors: AppColors
  lastToken: string | null
  onLoginSuccess: (token: string) => void
  userId?: number
  userName?: string
}) {
  const { t } = useTranslation()
  return (
    <>
      <Text style={[styles.sectionHeader, { color: colors.fontColorBase }]}>{t('passkeyDemo.fullExample')}</Text>
      <PasskeyAuthDemo
        userId={userId}
        userName={userName}
        onLoginSuccess={onLoginSuccess}
      />
      {lastToken ? <TokenCard token={lastToken} /> : null}
    </>
  )
}

function PaymentAmount({ colors }: { colors: AppColors }) {
  const { t } = useTranslation()
  return (
    <View style={styles.payInfo}>
      <Text style={[styles.payTitle, { color: colors.fontColorDark }]}>{t('passkeyDemo.orderAmount')}</Text>
      <Text style={styles.payAmount}>¥ 299.00</Text>
    </View>
  )
}

function PaymentAuthActions({ t }: { t: ReturnType<typeof useTranslation>['t'] }) {
  return (
    <PasskeyAuthBeta
      label={t('passkeyDemo.paymentAuth')}
      onAuthorized={() => {
        Alert.alert(t('passkeyDemo.authorization_success'), t('passkeyDemo.authorization_demo_message'))
      }}
      onError={(message) => {
        Alert.alert(t('passkeyDemo.authorization_failed'), message)
      }}
    />
  )
}

function PaymentAuthCard({ colors, cardBackgroundColor, t }: {
  colors: AppColors
  cardBackgroundColor: string
  t: ReturnType<typeof useTranslation>['t']
}) {
  return (
    <>
      <Text style={[styles.sectionHeader, { color: colors.fontColorBase }]}>
        {t('passkeyDemo.paymentSectionTitle')}
      </Text>
      <View style={[styles.payCard, { backgroundColor: cardBackgroundColor }]}>
        <PaymentAmount colors={colors} />
        <Text style={[styles.payHint, { color: colors.fontColorLight }]}>
          {t('passkeyDemo.paymentHint')}
        </Text>
        <PaymentAuthActions t={t} />
      </View>
    </>
  )
}

type PasskeyEnabledViewProps = {
  colors: AppColors
  cardBackgroundColor: string
  lastToken: string | null
  onLoginSuccess: (token: string) => void
  userId?: number
  userName?: string
  t: ReturnType<typeof useTranslation>['t']
}

function PasskeyIntroSections({ colors, cardBackgroundColor }: Pick<PasskeyEnabledViewProps, 'colors' | 'cardBackgroundColor'>) {
  return (
    <>
      <PasskeyPageHeader
        titleColor={colors.fontColorDark}
        subtitleColor={colors.fontColorLight}
      />
      <PasskeyFlowCard
        cardBackgroundColor={cardBackgroundColor}
        titleColor={colors.fontColorDark}
        descriptionColor={colors.fontColorLight}
      />
    </>
  )
}

function PasskeyDemoSections({ colors, cardBackgroundColor, lastToken, onLoginSuccess, userId, userName, t }: Pick<PasskeyEnabledViewProps, 'colors' | 'cardBackgroundColor' | 'lastToken' | 'onLoginSuccess' | 'userId' | 'userName' | 't'>) {
  return (
    <>
      <FullExampleSection
        colors={colors}
        lastToken={lastToken}
        onLoginSuccess={onLoginSuccess}
        userId={userId}
        userName={userName}
      />
      <PaymentAuthCard colors={colors} cardBackgroundColor={cardBackgroundColor} t={t} />
    </>
  )
}

function PasskeyDemoEnabledView(props: PasskeyEnabledViewProps) {
  return (
    <SafeAreaView style={[styles.safe, { backgroundColor: props.colors.background }]}>
      <ScrollView contentContainerStyle={styles.scroll} showsVerticalScrollIndicator={false}>
        <PasskeyIntroSections {...props} />
        <PasskeyDemoSections {...props} />
        <View style={styles.bottomSpace} />
      </ScrollView>
    </SafeAreaView>
  )
}

function createLoginSuccessHandler(setLastToken: (token: string) => void, t: Translate) {
  return (token: string) => {
    setLastToken(token)
    Alert.alert(
      t('passkeyDemo.loginSuccess'),
      t('passkeyDemo.tokenReceived', { token: token.slice(0, 40) }),
      [{ text: t('common.ok') }],
    )
  }
}

function PasskeyDisabledView({ colors }: { colors: AppColors }) {
  return (
    <PasskeyDisabledState
      backgroundColor={colors.background}
      titleColor={colors.fontColorDark}
      descriptionColor={colors.fontColorLight}
      iconColor={colors.fontColorDisabled}
    />
  )
}

function usePasskeyDemoController() {
  const { t } = useTranslation()
  const { userId, user } = useAuth()
  const colors = Colors[useColorScheme() ?? 'light']
  const [lastToken, setLastToken] = useState<string | null>(null)
  return {
    t,
    colors,
    cardBackgroundColor: colors.background === '#f8f8f8' ? '#fff' : '#1e2030',
    lastToken,
    onLoginSuccess: createLoginSuccessHandler(setLastToken, t),
    userId: userId ?? undefined,
    userName: user?.nickname ?? undefined
  }
}

export default function PasskeyDemoScreen() {
  const controller = usePasskeyDemoController()
  if (!FEATURE_PASSKEY_ENABLED) return <PasskeyDisabledView colors={controller.colors} />
  return <PasskeyDemoEnabledView {...controller} />
}

const styles = StyleSheet.create({
  safe: { flex: 1 },
  scroll: { paddingBottom: 40 },
  bottomSpace: { height: 50 },
  pageHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingTop: 24,
    paddingBottom: 8,
    gap: 14,
  },
  headerIcon: {
    width: 52,
    height: 52,
    borderRadius: 16,
    backgroundColor: '#fa436a',
    justifyContent: 'center',
    alignItems: 'center',
  },
  headerText: { flex: 1 },
  pageTitle: { fontSize: 20, fontWeight: '700' },
  pageSubtitle: { fontSize: 13, marginTop: 3 },
  infoCard: {
    marginHorizontal: 15,
    marginTop: 12,
    borderRadius: 14,
    padding: 16,
    shadowColor: '#000',
    shadowOpacity: 0.05,
    shadowRadius: 8,
    elevation: 2,
  },
  infoTitle: {
    fontSize: 14,
    fontWeight: '700',
    marginBottom: 12,
  },
  stepRow: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    marginBottom: 12,
    gap: 10,
  },
  stepIcon: {
    width: 26,
    height: 26,
    borderRadius: 8,
    justifyContent: 'center',
    alignItems: 'center',
    marginTop: 2,
  },
  stepContent: { flex: 1 },
  stepTitle: { fontSize: 13, fontWeight: '600', marginBottom: 2 },
  stepDesc: { fontSize: 12, lineHeight: 17 },
  sectionHeader: {
    fontSize: 12,
    fontWeight: '600',
    textTransform: 'uppercase',
    letterSpacing: 0.6,
    marginHorizontal: 20,
    marginTop: 24,
  },
  tokenCard: {
    marginHorizontal: 15,
    marginTop: 12,
    backgroundColor: '#1a1a2e',
    borderRadius: 10,
    padding: 12,
  },
  tokenLabel: {
    fontSize: 11,
    color: '#909399',
    marginBottom: 6,
  },
  tokenValue: {
    fontSize: 12,
    color: '#4cd964',
    fontFamily: 'monospace',
    lineHeight: 18,
  },
  payCard: {
    marginHorizontal: 15,
    marginTop: 12,
    borderRadius: 14,
    padding: 20,
    shadowColor: '#000',
    shadowOpacity: 0.05,
    shadowRadius: 8,
    elevation: 2,
  },
  payInfo: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 6,
  },
  payTitle: { fontSize: 15, fontWeight: '600' },
  payAmount: { fontSize: 22, fontWeight: '800', color: '#fa436a' },
  payHint: { fontSize: 12, marginBottom: 16 },
  disabledWrap: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 40,
    gap: 16,
  },
  disabledTitle: {
    fontSize: 18,
    fontWeight: '700',
    marginTop: 8,
  },
  disabledDesc: {
    fontSize: 13,
    lineHeight: 20,
    textAlign: 'center',
  },
})
