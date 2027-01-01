import React, { useEffect, useRef, useState } from 'react';
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  TouchableOpacity,
  ActivityIndicator,
  RefreshControl,
  Alert,
} from 'react-native';
import { useRouter } from 'expo-router';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useTranslation } from 'react-i18next';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { IconSymbol } from '@/components/ui/IconSymbol';
import { useAuth } from '@/contexts/AuthContext';
import { userApi, commissionApi } from '@/api/generated';

interface WalletData {
  integration: number;
  growth: number;
  commissionBalance: number;
}

type WalletActionKey = 'wallet.actions.topUp' | 'wallet.actions.withdraw' | 'wallet.actions.transactions';

const QUICK_ACTIONS: { labelKey: WalletActionKey; icon: React.ComponentProps<typeof IconSymbol>['name']; color: string }[] = [
  { labelKey: 'wallet.actions.topUp', icon: 'arrow.up.circle.fill', color: '#FF6B35' },
  { labelKey: 'wallet.actions.withdraw', icon: 'arrow.down.circle.fill', color: '#4CAF50' },
  { labelKey: 'wallet.actions.transactions', icon: 'clock.arrow.circlepath', color: '#2196F3' },
];

type AppColors = typeof Colors.light;
type AppRouter = ReturnType<typeof useRouter>;
type AuthUserId = ReturnType<typeof useAuth>['userId'];
type AuthFields = { isAuthenticated: boolean; userId: AuthUserId };
type Translate = ReturnType<typeof useTranslation>['t'];

function getAvailableBalance(data: unknown): number {
  if (typeof data !== 'object' || data === null || !('availableBalance' in data)) return 0
  const balance = data.availableBalance
  if (typeof balance === 'number' && Number.isFinite(balance)) return balance
  if (typeof balance === 'string' && balance.trim() && Number.isFinite(Number(balance))) return Number(balance)
  return 0
}

async function fetchWalletData(isAuthenticated: boolean, userId: AuthUserId): Promise<WalletData | null> {
  if (!isAuthenticated || !userId) return null;
  const [userRes, commRes] = await Promise.all([
    userApi.info({ xUserId: userId }),
    commissionApi.balance({ userId }).catch(() => null),
  ]);
  const user = userRes.data;
  return {
    integration: user?.integration ?? 0,
    growth: user?.growth ?? 0,
    commissionBalance: getAvailableBalance(commRes?.data),
  };
}

async function loadWalletDataFlow(isRefresh: boolean, state: WalletState & AuthFields, t: Translate, isCurrent: () => boolean) {
  if (!isCurrent()) return
  if (isRefresh) state.setRefreshing(true);
  else state.setLoading(true);
  try {
    const data = await fetchWalletData(state.isAuthenticated, state.userId);
    if (isCurrent() && data) state.setWalletData(data);
  } catch (error: unknown) {
    if (!isCurrent()) return
    console.error('Failed to load wallet data:', error);
    Alert.alert(t('common.error'), t('wallet.loadFailed'));
  } finally {
    if (isCurrent()) {
      state.setLoading(false);
      state.setRefreshing(false);
    }
  }
}

function useWalletState() {
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [walletData, setWalletData] = useState<WalletData>({ integration: 0, growth: 0, commissionBalance: 0 });
  return { loading, setLoading, refreshing, setRefreshing, walletData, setWalletData };
}

type WalletState = ReturnType<typeof useWalletState>;

function useWalletController() {
  const { t } = useTranslation();
  const router = useRouter();
  const colors = Colors[useColorScheme() ?? 'light'];
  const { isAuthenticated, userId } = useAuth();
  const state = useWalletState();
  const requestIdRef = useRef(0)
  const loadWalletData = (isRefresh = false) => {
    const requestId = ++requestIdRef.current
    return loadWalletDataFlow(isRefresh, { ...state, isAuthenticated, userId }, t, () => requestId === requestIdRef.current)
  }
  useWalletReset(isAuthenticated, userId, state.setWalletData, loadWalletData, requestIdRef)
  return { t, router, colors, isAuthenticated, userId, ...state, loadWalletData };
}

function useWalletReset(
  isAuthenticated: boolean,
  userId: number | null,
  setWalletData: WalletState['setWalletData'],
  loadWalletData: (isRefresh?: boolean) => Promise<void>,
  requestIdRef: { current: number },
) {
  useEffect(() => {
    setWalletData({ integration: 0, growth: 0, commissionBalance: 0 })
    void loadWalletData()
    return () => {
      requestIdRef.current += 1
    }
  }, [isAuthenticated, userId]);
}

interface WalletViewProps extends WalletState {
  t: Translate;
  router: AppRouter;
  colors: AppColors;
  isAuthenticated: boolean;
  userId: AuthUserId;
  loadWalletData: (isRefresh?: boolean) => Promise<void>;
}

function WalletHeader({ colors, handleBack, t }: { colors: AppColors; handleBack: () => void; t: Translate }) {
  return (
    <View style={[styles.header, { borderBottomColor: colors.border }]}>
      <TouchableOpacity style={styles.backBtn} onPress={handleBack} accessibilityRole="button" accessibilityLabel={t('common.back')}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('wallet.title')}</Text>
      <View style={styles.headerRight} />
    </View>
  );
}

function LoadingView({ colors, handleBack, t }: { colors: AppColors; handleBack: () => void; t: Translate }) {
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <WalletHeader colors={colors} handleBack={handleBack} t={t} />
      <View style={styles.center}>
        <ActivityIndicator size="large" color={colors.tint} />
      </View>
    </SafeAreaView>
  );
}

function BalanceCard({ integration, colors, t }: { integration: number; colors: AppColors; t: Translate }) {
  return (
    <View style={[styles.balanceCard, { backgroundColor: colors.primary }]}>
      <Text style={styles.balanceLabel}>{t('wallet.availablePoints')}</Text>
      <Text style={styles.balanceAmount}>{integration}</Text>
      <Text style={styles.balanceUnit}>{t('wallet.pointsUnit')}</Text>
    </View>
  );
}

function QuickActionItem({ action, colors, label }: { action: typeof QUICK_ACTIONS[number]; colors: AppColors; label: string }) {
  return (
    <View accessible accessibilityLabel={label} style={[styles.actionItem, { backgroundColor: colors.card }]}>
      <IconSymbol name={action.icon} size={28} color={action.color} />
      <Text style={[styles.actionText, { color: colors.text }]}>{label}</Text>
    </View>
  );
}

function QuickActions({ colors, t }: { colors: AppColors; t: Translate }) {
  return (
    <View style={styles.quickActions}>
      {QUICK_ACTIONS.map(action => <QuickActionItem key={action.labelKey} action={action} colors={colors} label={t(action.labelKey)} />)}
    </View>
  );
}

function DetailRow({ label, value, colors }: { label: string; value: string; colors: AppColors }) {
  return (
    <View style={[styles.detailRow, { borderBottomColor: colors.border }]}>
      <Text style={[styles.detailLabel, { color: colors.textSecondary }]}>{label}</Text>
      <Text style={[styles.detailValue, { color: colors.text }]}>{value}</Text>
    </View>
  );
}

function AssetDetails({ walletData, colors, t }: { walletData: WalletData; colors: AppColors; t: Translate }) {
  return (
    <View style={[styles.detailSection, { backgroundColor: colors.card }]}>
      <Text style={[styles.sectionTitle, { color: colors.text }]} accessibilityRole="header">{t('wallet.assetDetails')}</Text>
      <DetailRow label={t('wallet.points')} value={String(walletData.integration)} colors={colors} />
      <DetailRow label={t('wallet.growth')} value={String(walletData.growth)} colors={colors} />
      {walletData.commissionBalance > 0 && <DetailRow label={t('wallet.commissionBalance')} value={`¥${walletData.commissionBalance.toFixed(2)}`} colors={colors} />}
    </View>
  );
}

function WalletView(props: WalletViewProps) {
  const { colors, router, refreshing, walletData, loadWalletData, t } = props;
  const handleBack = () => router.back();
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <WalletHeader colors={colors} handleBack={handleBack} t={t} />
      <ScrollView showsVerticalScrollIndicator={false} refreshControl={<RefreshControl refreshing={refreshing} onRefresh={() => loadWalletData(true)} />}>
        <BalanceCard integration={walletData.integration} colors={colors} t={t} />
        <QuickActions colors={colors} t={t} />
        <AssetDetails walletData={walletData} colors={colors} t={t} />
        <View style={styles.bottomSpacer} />
      </ScrollView>
    </SafeAreaView>
  );
}

export default function WalletScreen() {
  const controller = useWalletController();
  if (controller.loading) {
    return <LoadingView colors={controller.colors} handleBack={() => controller.router.back()} t={controller.t} />;
  }
  return <WalletView {...controller} />;
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 12,
    borderBottomWidth: StyleSheet.hairlineWidth,
  },
  backBtn: { padding: 8 },
  headerTitle: {
    flex: 1,
    fontSize: 18,
    fontWeight: '600',
    textAlign: 'center',
    marginRight: 40,
  },
  headerRight: { width: 40 },
  center: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  balanceCard: {
    margin: 16,
    padding: 24,
    borderRadius: 16,
    alignItems: 'center',
  },
  balanceLabel: {
    fontSize: 14,
    color: 'rgba(255,255,255,0.8)',
    marginBottom: 8,
  },
  balanceAmount: {
    fontSize: 48,
    fontWeight: '700',
    color: '#fff',
  },
  balanceUnit: {
    fontSize: 14,
    color: 'rgba(255,255,255,0.8)',
    marginTop: 4,
  },
  quickActions: {
    flexDirection: 'row',
    paddingHorizontal: 16,
    marginBottom: 16,
    gap: 12,
  },
  actionItem: {
    flex: 1,
    alignItems: 'center',
    padding: 16,
    borderRadius: 12,
  },
  actionText: {
    fontSize: 13,
    marginTop: 8,
  },
  detailSection: {
    marginHorizontal: 16,
    borderRadius: 12,
    padding: 16,
  },
  sectionTitle: {
    fontSize: 16,
    fontWeight: '600',
    marginBottom: 12,
  },
  detailRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: 12,
    borderBottomWidth: StyleSheet.hairlineWidth,
  },
  detailLabel: {
    fontSize: 14,
  },
  detailValue: {
    fontSize: 14,
    fontWeight: '500',
  },
  bottomSpacer: {
    height: 40,
  },
});
