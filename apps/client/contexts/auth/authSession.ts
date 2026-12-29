import i18n from '@/i18n';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { userApi, ssoApi } from '@/api/generated';
import type { UserDTO, LoginResponseDTO } from '@/src/generated/api/models';
import { getToken, setToken as persistToken, clearToken } from '@/lib/auth/tokenStorage';
import { assertSuccess } from '@/lib/api/errors';

const USER_ID_KEY = '@meta_web_three:user_id';
const USER_DATA_KEY = '@meta_web_three:user_data';

export interface AuthSession {
  token: string;
  userId: number;
  userData: UserDTO | null;
}

export interface CredentialLoginResult {
  response: LoginResponseDTO;
  session: AuthSession;
}

export function isValidUserId(userId: unknown): userId is number {
  return typeof userId === 'number' && Number.isSafeInteger(userId) && userId > 0;
}

export async function persistSession(session: AuthSession): Promise<void> {
  await Promise.all([
    persistToken(session.token),
    AsyncStorage.setItem(USER_ID_KEY, session.userId.toString()),
    session.userData
      ? AsyncStorage.setItem(USER_DATA_KEY, JSON.stringify(session.userData))
      : AsyncStorage.removeItem(USER_DATA_KEY),
  ]);
}

export async function loadUserProfile(userId: number): Promise<UserDTO | null> {
  const response = await userApi.info({ xUserId: userId });
  assertSuccess(response, i18n.t('auth.profile_validation_failed'));
  const userData = response.data;
  if (!userData) return null;
  if (!isValidUserId(userData.id)) {
    throw new Error(i18n.t('auth.invalid_user_profile'));
  }
  await AsyncStorage.setItem(USER_DATA_KEY, JSON.stringify(userData));
  return userData;
}

export async function restoreAuthSession(): Promise<AuthSession | null> {
  const [token, storedUserId, storedUserData] = await Promise.all([
    getToken(),
    AsyncStorage.getItem(USER_ID_KEY),
    AsyncStorage.getItem(USER_DATA_KEY),
  ]);
  if (!token || !storedUserId) return null;
  const userId = Number(storedUserId);
  if (!isValidUserId(userId)) throw new Error(i18n.t('auth.invalid_stored_session'));
  let cachedUser: UserDTO | null = null;
  if (storedUserData) {
    try {
      cachedUser = JSON.parse(storedUserData) as UserDTO;
    } catch {
      cachedUser = null;
    }
  }
  const userData = await loadUserProfile(userId);
  return { token, userId, userData: userData ?? cachedUser };
}

export async function clearStoredAuthSession(): Promise<void> {
  await Promise.all([
    clearToken(),
    AsyncStorage.removeItem(USER_ID_KEY),
    AsyncStorage.removeItem(USER_DATA_KEY),
  ]);
}

export async function requestCredentialLogin(email: string, password: string): Promise<CredentialLoginResult> {
  const response = await userApi.signIn({ email, password });
  assertSuccess(response, i18n.t('auth.login_failed'));
  const data = response.data;
  if (!data?.token || !data.user || !isValidUserId(data.user.id)) {
    throw new Error(i18n.t('auth.invalid_login_response'));
  }
  return {
    response,
    session: { token: data.token, userId: data.user.id, userData: data.user },
  };
}

export async function requestSsoLogin(username: string, password: string): Promise<AuthSession & { tokenHead: string }> {
  const response = await ssoApi.login({ username, password });
  assertSuccess(response, i18n.t('auth.sso_login_failed'));
  const data = response.data;
  if (!data?.token || !data.tokenHead) throw new Error(i18n.t('auth.invalid_sso_login_response'));
  const token = data.tokenHead + data.token;
  await persistToken(token);
  try {
    const infoResponse = await ssoApi.info1({ xUserId: 0 });
    assertSuccess(infoResponse, i18n.t('auth.login_info_validation_failed'));
    const userData = infoResponse.data as UserDTO | undefined;
    if (!userData || !isValidUserId(userData.id)) {
      throw new Error(i18n.t('auth.invalid_sso_profile'));
    }
    return { token, tokenHead: data.tokenHead, userId: userData.id, userData };
  } catch (error: unknown) {
    await clearToken();
    throw error;
  }
}

export async function requestPhoneLogin(phone: string, authCode: string): Promise<AuthSession> {
  const response = await ssoApi.loginByPhone({ telephone: phone, authCode });
  assertSuccess(response, i18n.t('auth.phone_login_failed'));
  const { token, tokenHead } = response.data ?? {};
  if (!token || !tokenHead) throw new Error(i18n.t('auth.invalid_phone_login_response'));
  const fullToken = tokenHead + token;
  await persistToken(fullToken);
  try {
    const infoResponse = await ssoApi.info1({ xUserId: 0 });
    assertSuccess(infoResponse, i18n.t('auth.login_info_validation_failed'));
    const userData = infoResponse.data as UserDTO | undefined;
    if (!userData || !isValidUserId(userData.id)) {
      throw new Error(i18n.t('auth.invalid_phone_profile'));
    }
    return { token: fullToken, userId: userData.id, userData };
  } catch (error: unknown) {
    await clearToken();
    throw error;
  }
}

export async function registerUser(email: string, password: string, referrerId?: number): Promise<void> {
  const params: { email: string; password: string; typeId: number; referrerId?: number } = {
    email,
    password,
    typeId: 1,
  };
  if (referrerId) params.referrerId = referrerId;
  assertSuccess(await userApi.create({ requestBody: params }), i18n.t('auth.register_failed'));
}

export async function registerWithSso(username: string, password: string): Promise<void> {
  assertSuccess(await ssoApi.register({ username, password }), i18n.t('auth.sso_register_failed'));
}

export async function requestAuthCode(telephone: string): Promise<void> {
  assertSuccess(await ssoApi.getAuthCode({ telephone }), i18n.t('auth.code_send_failed'));
}

export async function requestPasswordReset(telephone: string, password: string, authCode: string): Promise<void> {
  assertSuccess(await ssoApi.updatePassword({ telephone, password, authCode }), i18n.t('auth.password_reset_failed'));
}
