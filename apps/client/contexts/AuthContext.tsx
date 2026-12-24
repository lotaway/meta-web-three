import React, { createContext, useContext, useState, useEffect, ReactNode } from 'react';
import { ssoApi } from '@/api/generated';
import type { UserDTO, LoginResponseDTO } from '@/src/generated/api/models';
import { assertSuccess } from '@/lib/api/errors';
import type { AuthSession } from './auth/authSession';
import {
  
  clearStoredAuthSession,
  isValidUserId,
  loadUserProfile,
  persistSession,
  registerUser,
  registerWithSso as requestSsoRegistration,
  requestCredentialLogin,
  requestPhoneLogin,
  requestSsoLogin,
  restoreAuthSession,
} from './auth/authSession';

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
    void loadAuthState();
  }, []);

  function applySession(session: AuthSession) {
    setAuthToken(session.token);
    setUserId(session.userId);
    setUser(session.userData);
    setIsAuthenticated(true);
  }

  async function loadAuthState() {
    try {
      const session = await restoreAuthSession();
      if (session) applySession(session);
    } catch (error) {
      console.error('Failed to restore auth state:', error);
      await clearAuthState();
    } finally {
      setIsLoading(false);
    }
  }

  async function login(newToken: string, newUserId: number, userData?: UserDTO) {
    if (!isValidUserId(newUserId)) throw new Error('Login requires a valid user ID');
    const session = { token: newToken, userId: newUserId, userData: userData ?? null };
    await persistSession(session);
    applySession(session);
    const profile = await loadUserProfile(newUserId);
    if (profile) setUser(profile);
  }

  async function loginWithCredentials(email: string, password: string): Promise<LoginResponseDTO> {
    try {
      const result = await requestCredentialLogin(email, password);
      await persistSession(result.session);
      applySession(result.session);
      return result.response;
    } catch (error) {
      console.error('Failed to login with credentials:', error);
      throw error;
    }
  }

  async function loginWithSso(username: string, password: string): Promise<{ token: string; tokenHead: string }> {
    try {
      const session = await requestSsoLogin(username, password);
      await persistSession(session);
      applySession(session);
      return { token: session.token.slice(session.tokenHead.length), tokenHead: session.tokenHead };
    } catch (error) {
      console.error('Failed to login with SSO:', error);
      throw error;
    }
  }

  async function loginWithPhone(phone: string, authCode: string) {
    try {
      const session = await requestPhoneLogin(phone, authCode);
      await persistSession(session);
      applySession(session);
    } catch (error) {
      console.error('Failed to login with phone:', error);
      throw error;
    }
  }

  async function register(email: string, password: string, referrerId?: number) {
    try {
      await registerUser(email, password, referrerId);
    } catch (error) {
      console.error('Failed to register:', error);
      throw error;
    }
  }

  async function registerWithSso(username: string, password: string) {
    try {
      await requestSsoRegistration(username, password);
    } catch (error) {
      console.error('Failed to register with SSO:', error);
      throw error;
    }
  }

  async function clearAuthState() {
    try {
      await clearStoredAuthSession();
    } catch (error) {
      console.error('Failed to clear auth state:', error);
    } finally {
      setUser(null);
      setAuthToken(null);
      setUserId(null);
      setIsAuthenticated(false);
    }
  }

  async function logout() {
    await clearAuthState();
  }

  async function refreshUser() {
    if (!userId) return;
    try {
      const profile = await loadUserProfile(userId);
      if (profile) setUser(profile);
    } catch (error) {
      console.error('Failed to refresh user:', error);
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
  if (context === undefined) throw new Error('useAuth must be used within an AuthProvider');
  return context;
}
