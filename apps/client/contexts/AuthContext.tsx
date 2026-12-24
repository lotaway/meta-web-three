import React, { createContext, useContext, useState, useEffect, ReactNode } from 'react';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { userApi, ssoApi } from '@/api/generated';
import type { UserDTO, LoginResponseDTO } from '@/src/generated/api/models';
import { getToken, setToken as persistToken, clearToken } from '@/lib/auth/tokenStorage';
import { assertSuccess } from '@/lib/api/errors';

const USER_ID_KEY = '@meta_web_three:user_id';
const USER_DATA_KEY = '@meta_web_three:user_data';

function isValidUserId(userId: unknown): userId is number {
  return typeof userId === 'number' && Number.isSafeInteger(userId) && userId > 0;
}

interface PhoneLoginSession {
  token: string;
  userId: number;
  userData: UserDTO;
}

async function requestPhoneLogin(phone: string, authCode: string): Promise<PhoneLoginSession> {
  const response = await ssoApi.loginByPhone({ telephone: phone, authCode });
  assertSuccess(response, '手机号登录失败');
  const { token, tokenHead } = response.data ?? {};
  if (!token || !tokenHead) {
    throw new Error('Invalid phone login response');
  }
  const fullToken = tokenHead + token;
  await persistToken(fullToken);
  try {
    const infoResponse = await ssoApi.info1({ xUserId: 0 });
    assertSuccess(infoResponse, '登录信息校验失败');
    const userData = infoResponse.data as UserDTO | undefined;
    if (!userData) {
      throw new Error('Unable to load user profile after phone login');
    }
    if (!isValidUserId(userData.id)) {
      throw new Error('Phone login response is missing a valid user ID');
    }
    return { token: fullToken, userId: userData.id, userData };
  } catch (error) {
    await clearToken();
    throw error;
  }
}

async function persistSession(token: string, userId: number, userData: UserDTO): Promise<void> {
  await Promise.all([
    persistToken(token),
    AsyncStorage.setItem(USER_ID_KEY, userId.toString()),
    AsyncStorage.setItem(USER_DATA_KEY, JSON.stringify(userData)),
  ]);
}

interface AuthContextType {
  isAuthenticated: boolean;
  isLoading: boolean;
  user: UserDTO | null;
  token: string | null;
  userId: number | null;
  login: (token: string, userId: number, userData?: UserDTO) => Promise<void>;
  loginWithCredentials: (email: string, password: string) => Promise<LoginResponseDTO>;
  loginWithSso: (username: string, password: string) => Promise<{ token: string; tokenHead: string }>;
  loginWithPhone: (phone: string, authCode: string) => Promise<void>;
  forgotPassword: (telephone: string, password: string, authCode: string) => Promise<void>;
  getAuthCode: (telephone: string) => Promise<void>;
  register: (email: string, password: string, referrerId?: number) => Promise<void>;
  registerWithSso: (username: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
  refreshUser: () => Promise<void>;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [user, setUser] = useState<UserDTO | null>(null);
  const [token, setAuthToken] = useState<string | null>(null);
  const [userId, setUserId] = useState<number | null>(null);

  useEffect(() => {
    loadAuthState();
  }, []);

  async function loadAuthState() {
    try {
      const [storedToken, storedUserId, storedUserData] = await Promise.all([
        getToken(),
        AsyncStorage.getItem(USER_ID_KEY),
        AsyncStorage.getItem(USER_DATA_KEY),
      ]);

      if (storedToken && storedUserId) {
        const uid = Number(storedUserId);
        if (!Number.isSafeInteger(uid) || uid <= 0) {
          await clearAuthState();
          return;
        }
        setAuthToken(storedToken);
        setUserId(uid);
        setIsAuthenticated(true);
        
        if (storedUserData) {
          try {
            setUser(JSON.parse(storedUserData));
          } catch {
            // userData parse error, will refresh from API
          }
        }
        
        // 获取最新用户信息
        try {
          const response = await userApi.info({ xUserId: uid });
          assertSuccess(response, '登录信息校验失败');
          if (response.data) {
            setUser(response.data);
            await AsyncStorage.setItem(USER_DATA_KEY, JSON.stringify(response.data));
          }
        } catch (error) {
          console.error('Failed to fetch user info:', error);
          await clearAuthState();
        }
      }
    } catch (error) {
      console.error('Failed to load auth state:', error);
    } finally {
      setIsLoading(false);
    }
  }

  async function login(newToken: string, newUserId: number, userData?: UserDTO) {
    if (!isValidUserId(newUserId)) {
      throw new Error('Login requires a valid user ID');
    }
    try {
      await Promise.all([
        persistToken(newToken),
        AsyncStorage.setItem(USER_ID_KEY, newUserId.toString()),
      ]);

      if (userData) {
        await AsyncStorage.setItem(USER_DATA_KEY, JSON.stringify(userData));
        setUser(userData);
      }

      setAuthToken(newToken);
      setUserId(newUserId);
      setIsAuthenticated(true);

      // 获取用户信息
      const response = await userApi.info({ xUserId: newUserId });
      assertSuccess(response, '登录信息校验失败');
      if (response.data) {
        setUser(response.data);
        await AsyncStorage.setItem(USER_DATA_KEY, JSON.stringify(response.data));
      }
    } catch (error) {
      console.error('Failed to login:', error);
      throw error;
    }
  }

  async function loginWithCredentials(email: string, password: string): Promise<LoginResponseDTO> {
    try {
      const response = await userApi.signIn({ email, password });
      assertSuccess(response, '登录失败');
      if (response.data && response.data.token && response.data.user) {
        const { token: newToken, user: userData } = response.data;
        if (!isValidUserId(userData.id)) {
          throw new Error('Login response is missing a valid user ID');
        }
        const uid = userData.id;
        
        await Promise.all([
          persistToken(newToken),
          AsyncStorage.setItem(USER_ID_KEY, uid.toString()),
          AsyncStorage.setItem(USER_DATA_KEY, JSON.stringify(userData)),
        ]);

        setAuthToken(newToken);
        setUserId(uid);
        setUser(userData);
        setIsAuthenticated(true);
        
        return response.data;
      }
      throw new Error('Invalid login response');
    } catch (error) {
      console.error('Failed to login with credentials:', error);
      throw error;
    }
  }

  async function loginWithSso(username: string, password: string): Promise<{ token: string; tokenHead: string }> {
    try {
      const response = await ssoApi.login({ username, password });
      assertSuccess(response, 'SSO 登录失败');
      const loginData = response.data;
      if (!loginData?.token || !loginData?.tokenHead) {
        throw new Error('Invalid SSO login response');
      }
      const { token: newToken, tokenHead } = loginData;
      
      const fullToken = tokenHead + newToken;
      await persistToken(fullToken);
      try {
        const infoResponse = await ssoApi.info1({ xUserId: 0 });
        assertSuccess(infoResponse, '登录信息校验失败');
        const userData = infoResponse.data as UserDTO | undefined;
        if (!userData) {
          throw new Error('Unable to load user profile after SSO login');
        }
        if (!isValidUserId(userData.id)) {
          throw new Error('SSO login response is missing a valid user ID');
        }
        const uid = userData.id;
        await Promise.all([
          AsyncStorage.setItem(USER_ID_KEY, uid.toString()),
          AsyncStorage.setItem(USER_DATA_KEY, JSON.stringify(userData)),
        ]);
        setAuthToken(fullToken);
        setUserId(uid);
        setUser(userData);
        setIsAuthenticated(true);
      } catch (error) {
        await clearToken();
        throw error;
      }
      return loginData as { token: string; tokenHead: string };
    } catch (error) {
      console.error('Failed to login with SSO:', error);
      throw error;
    }
  }

  async function register(email: string, password: string, referrerId?: number) {
    try {
      const params: { [key: string]: any } = {
        email,
        password,
        typeId: 1,
      };
      if (referrerId) {
        params.referrerId = referrerId;
      }
      
      const response = await userApi.create({ requestBody: params });
      assertSuccess(response, '注册失败');
    } catch (error) {
      console.error('Failed to register:', error);
      throw error;
    }
  }

  async function registerWithSso(username: string, password: string) {
    try {
      const response = await ssoApi.register({ username, password });
      assertSuccess(response, 'SSO 注册失败');
    } catch (error) {
      console.error('Failed to register with SSO:', error);
      throw error;
    }
  }

  async function logout() {
    await clearAuthState();
  }

  async function clearAuthState() {
    try {
      await Promise.all([
        clearToken(),
        AsyncStorage.removeItem(USER_ID_KEY),
        AsyncStorage.removeItem(USER_DATA_KEY),
      ]);
    } catch (error) {
      console.error('Failed to clear auth state:', error);
    } finally {
      setUser(null);
      setAuthToken(null);
      setUserId(null);
      setIsAuthenticated(false);
    }
  }

  async function refreshUser() {
    if (!userId) return;
    
    try {
      const response = await userApi.info({ xUserId: userId });
      assertSuccess(response, '用户信息刷新失败');
      if (response.data) {
        setUser(response.data);
        await AsyncStorage.setItem(USER_DATA_KEY, JSON.stringify(response.data));
      }
    } catch (error) {
      console.error('Failed to refresh user:', error);
      throw error;
    }
  }

  async function loginWithPhone(phone: string, authCode: string) {
    try {
      const session = await requestPhoneLogin(phone, authCode);
      await persistSession(session.token, session.userId, session.userData);
      setAuthToken(session.token);
      setUserId(session.userId);
      setUser(session.userData);
      setIsAuthenticated(true);
    } catch (error) {
      console.error('Failed to login with phone:', error);
      throw error;
    }
  }

  async function getAuthCode(telephone: string) {
    try {
      assertSuccess(await ssoApi.getAuthCode({ telephone }), '验证码发送失败');
    } catch (error) {
      console.error('Failed to get auth code:', error);
      throw error;
    }
  }

  async function forgotPassword(telephone: string, password: string, authCode: string) {
    try {
      assertSuccess(await ssoApi.updatePassword({ telephone, password, authCode }), '密码修改失败');
    } catch (error) {
      console.error('Failed to update password:', error);
      throw error;
    }
  }

  return (
    <AuthContext.Provider
      value={{
        isAuthenticated,
        isLoading,
        user,
        token,
        userId,
        login,
        loginWithCredentials,
        loginWithSso,
        loginWithPhone,
        getAuthCode,
        forgotPassword,
        register,
        registerWithSso,
        logout,
        refreshUser,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (context === undefined) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}
