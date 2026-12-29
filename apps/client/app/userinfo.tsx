import React, { useEffect, useRef, useState } from 'react';
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  TouchableOpacity,
  TextInput,
  Image,
  ActivityIndicator,
  Alert,
} from 'react-native';
import { useRouter } from 'expo-router';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useTranslation } from 'react-i18next';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { IconSymbol } from '@/components/ui/IconSymbol';
import { useAuth } from '@/contexts/AuthContext';
import { userApi } from '@/api/generated'
import { apiClient } from '@/src/lib/api';

type AppColors = typeof Colors.light;
type AppRouter = ReturnType<typeof useRouter>;
type AuthUserId = ReturnType<typeof useAuth>['userId'];
type Translate = ReturnType<typeof useTranslation>['t'];

async function loadUserInfoData(userId: number, state: UserInfoState, t: Translate, isCurrent: () => boolean) {
  state.setLoading(true);
  try {
    const response = await userApi.info({ xUserId: userId });
    if (!isCurrent()) return
    const user = response.data;
    if (user) {
      state.setNickname(user.nickname || user.username || '');
      state.setEmail(user.email || '');
      state.setAvatar(user.avatar || '');
    }
  } catch (error: unknown) {
    if (!isCurrent()) return
    console.error('Failed to load user info:', error);
    Alert.alert(t('common.error'), t('userInfo.loadFailed'));
  } finally {
    if (isCurrent()) state.setLoading(false);
  }
}

async function requestSaveNickname(nickname: string): Promise<void> {
  await apiClient.put('/mall-user-service/user/info', { nickname: nickname.trim() })
}

async function saveUserInfo(nickname: string, router: AppRouter, state: UserInfoState, t: Translate) {
  if (!nickname.trim()) {
    Alert.alert(t('common.error'), t('userInfo.nicknameRequired'));
    return;
  }
  state.setSaving(true);
  try {
    await requestSaveNickname(nickname)
    Alert.alert(t('common.success'), t('userInfo.saveSuccess'))
    router.back()
  } catch (error: unknown) {
    console.error('Failed to save user info:', error)
    Alert.alert(t('common.error'), t('userInfo.saveFailed'));
  } finally {
    state.setSaving(false);
  }
}

function useUserInfoState() {
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [nickname, setNickname] = useState('');
  const [email, setEmail] = useState('');
  const [avatar, setAvatar] = useState('');
  return { loading, setLoading, saving, setSaving, nickname, setNickname, email, setEmail, avatar, setAvatar };
}

type UserInfoState = ReturnType<typeof useUserInfoState>;

function useUserInfoLoader(isAuthenticated: boolean, userId: number | null, state: UserInfoState, t: Translate) {
  const requestIdRef = useRef(0)
  useEffect(() => {
    const requestId = ++requestIdRef.current
    const isCurrent = () => requestId === requestIdRef.current
    state.setNickname('')
    state.setEmail('')
    state.setAvatar('')
    if (isAuthenticated && userId) void loadUserInfoData(userId, state, t, isCurrent)
    else state.setLoading(false)
    return () => { requestIdRef.current += 1 }
  }, [isAuthenticated, userId, t, state.setLoading, state.setNickname, state.setEmail, state.setAvatar])
}

function useUserInfoController() {
  const { t } = useTranslation()
  const router = useRouter()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const { isAuthenticated, userId } = useAuth()
  const state = useUserInfoState()
  useUserInfoLoader(isAuthenticated, userId, state, t)
  return { t, router, colors, ...state, handleBack: () => router.back(), handleSave: () => saveUserInfo(state.nickname, router, state, t) }
}

interface UserInfoViewProps extends UserInfoState {
  t: Translate;
  router: AppRouter;
  colors: AppColors;
  handleBack: () => void;
  handleSave: () => void;
}

function UserInfoHeader({ colors, handleBack, handleSave, saving, showSave, t }: Pick<UserInfoViewProps, 'colors' | 'handleBack' | 'handleSave' | 't'> & { saving: boolean; showSave: boolean }) {
  return (
    <View style={showSave ? [styles.header, { borderBottomColor: colors.border }] : styles.header}>
      <TouchableOpacity style={styles.backBtn} onPress={handleBack} accessibilityRole="button" accessibilityLabel={t('common.back')}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('userInfo.title')}</Text>
      {showSave ? (
        <TouchableOpacity onPress={handleSave} disabled={saving} accessibilityRole="button" accessibilityLabel={t('common.save')} accessibilityState={{ disabled: saving, busy: saving }}>
          <Text style={[styles.saveBtn, { color: colors.primary }]}>{saving ? t('userInfo.saving') : t('common.save')}</Text>
        </TouchableOpacity>
      ) : (
        <View style={styles.headerRight} />
      )}
    </View>
  );
}

function LoadingView(props: UserInfoViewProps) {
  const { colors } = props;
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <UserInfoHeader {...props} saving={false} showSave={false} />
      <View style={styles.center}>
        <ActivityIndicator size="large" color={colors.tint} />
      </View>
    </SafeAreaView>
  );
}

function AvatarSection({ avatar, colors, t }: Pick<UserInfoViewProps, 'colors' | 't'> & { avatar: string }) {
  return (
    <View style={[styles.avatarSection, { backgroundColor: colors.card }]}>
      <Image source={{ uri: avatar || 'https://via.placeholder.com/80' }} style={styles.avatar} accessibilityLabel={t('userInfo.avatar')} />
      
    </View>
  );
}

function FormSection({ nickname, setNickname, email, colors, t }: Pick<UserInfoViewProps, 'colors' | 'nickname' | 'setNickname' | 'email' | 't'>) {
  return (
    <View style={[styles.formSection, { backgroundColor: colors.card }]}>
      <View style={[styles.formRow, { borderBottomColor: colors.border }]}>
        <Text style={[styles.formLabel, { color: colors.text }]}>{t('userInfo.nickname')}</Text>
        <TextInput style={[styles.formInput, { color: colors.text }]} value={nickname} onChangeText={setNickname} accessibilityLabel={t('userInfo.nickname')} placeholder={t('userInfo.nicknamePlaceholder')} placeholderTextColor={colors.textSecondary} />
      </View>
      <View style={styles.formRow}>
        <Text style={[styles.formLabel, { color: colors.text }]}>{t('userInfo.email')}</Text>
        <Text style={[styles.formValue, { color: colors.textSecondary }]}>{email}</Text>
      </View>
    </View>
  );
}

function UserInfoView(props: UserInfoViewProps) {
  const { colors, nickname, setNickname, email, avatar, saving, t } = props;
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <UserInfoHeader {...props} saving={saving} showSave />
      <ScrollView showsVerticalScrollIndicator={false}>
        <AvatarSection avatar={avatar} colors={colors} t={t} />
        <FormSection nickname={nickname} setNickname={setNickname} email={email} colors={colors} t={t} />
        <View style={styles.bottomSpacer} />
      </ScrollView>
    </SafeAreaView>
  );
}

export default function UserInfoScreen() {
  const controller = useUserInfoController();
  return controller.loading ? <LoadingView {...controller} /> : <UserInfoView {...controller} />;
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
  saveBtn: {
    fontSize: 16,
    fontWeight: '500',
  },
  center: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  avatarSection: {
    alignItems: 'center',
    paddingVertical: 32,
    marginTop: 16,
    marginHorizontal: 16,
    borderRadius: 12,
  },
  avatar: {
    width: 80,
    height: 80,
    borderRadius: 40,
  },
  formSection: {
    marginHorizontal: 16,
    marginTop: 16,
    borderRadius: 12,
  },
  formRow: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 16,
    borderBottomWidth: StyleSheet.hairlineWidth,
  },
  formLabel: {
    fontSize: 15,
    width: 60,
  },
  formInput: {
    flex: 1,
    fontSize: 15,
    padding: 0,
  },
  formValue: {
    fontSize: 15,
    flex: 1,
  },
  bottomSpacer: {
    height: 40,
  },
});
