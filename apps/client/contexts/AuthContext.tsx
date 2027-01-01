import React, { createContext, useContext, useState, useEffect, useMemo, ReactNode } from 'react';
import type { UserDTO, LoginResponseDTO } from '@/src/generated/api/models';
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
  requestAuthCode,
  requestPasswordReset,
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

type AuthStateAccess = {
  setAuthToken: (value: string | null) => void;
  setUser: (value: UserDTO | null) => void;
  setUserId: (value: number | null) => void;
  setIsAuthenticated: (value: boolean) => void;
  setIsLoading: (value: boolean) => void;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

function applySessionTo(session: AuthSession, state: AuthStateAccess) {
  state.setAuthToken(session.token);
  state.setUserId(session.userId);
  state.setUser(session.userData);
  state.setIsAuthenticated(true);
}

async function clearAuthStateFor(state: AuthStateAccess) {
  try {
    await clearStoredAuthSession();
  } catch (error: unknown) {
    console.error('Failed to clear auth state:', error);
  } finally {
    state.setUser(null);
    state.setAuthToken(null);
    state.setUserId(null);
    state.setIsAuthenticated(false);
  }
}

async function restoreInto(state: AuthStateAccess) {
  try {
    const session = await restoreAuthSession();
    if (session) applySessionTo(session, state);
  } catch (error: unknown) {
    console.error('Failed to restore auth state:', error);
    await clearAuthStateFor(state);
  } finally {
    state.setIsLoading(false);
  }
}

async function loginAction(state: AuthStateAccess, newToken: string, newUserId: number, userData?: UserDTO) {
  if (!isValidUserId(newUserId)) throw new Error('Login requires a valid user ID');
  const session = { token: newToken, userId: newUserId, userData: userData ?? null };
  await persistSession(session);
  applySessionTo(session, state);
  const profile = await loadUserProfile(newUserId);
  if (profile) state.setUser(profile);
}

async function credentialLoginAction(state: AuthStateAccess, email: string, password: string): Promise<LoginResponseDTO> {
  try {
    const result = await requestCredentialLogin(email, password);
    await persistSession(result.session);
    applySessionTo(result.session, state);
    return result.response;
  } catch (error: unknown) {
    console.error('Failed to login with credentials:', error);
    throw error;
  }
}

async function ssoLoginAction(state: AuthStateAccess, username: string, password: string): Promise<{ token: string; tokenHead: string }> {
  try {
    const session = await requestSsoLogin(username, password);
    await persistSession(session);
    applySessionTo(session, state);
    return { token: session.token.slice(session.tokenHead.length), tokenHead: session.tokenHead };
  } catch (error: unknown) {
    console.error('Failed to login with SSO:', error);
    throw error;
  }
}

async function phoneLoginAction(state: AuthStateAccess, phone: string, authCode: string) {
  try {
    const session = await requestPhoneLogin(phone, authCode);
    await persistSession(session);
    applySessionTo(session, state);
  } catch (error: unknown) {
    console.error('Failed to login with phone:', error);
    throw error;
  }
}

async function registerAction(email: string, password: string, referrerId?: number) {
  try {
    await registerUser(email, password, referrerId);
  } catch (error: unknown) {
    console.error('Failed to register:', error);
    throw error;
  }
}

async function ssoRegisterAction(username: string, password: string) {
  try {
    await requestSsoRegistration(username, password);
  } catch (error: unknown) {
    console.error('Failed to register with SSO:', error);
    throw error;
  }
}

async function refreshUserAction(state: AuthStateAccess, userId: number | null) {
  if (!userId) return;
  try {
    const profile = await loadUserProfile(userId);
    if (profile) state.setUser(profile);
  } catch (error: unknown) {
    console.error('Failed to refresh user:', error);
    throw error;
  }
}

function useAuthState() {
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [user, setUser] = useState<UserDTO | null>(null);
  const [token, setAuthToken] = useState<string | null>(null);
  const [userId, setUserId] = useState<number | null>(null);
  const state = useMemo<AuthStateAccess>(() => ({ setAuthToken, setUser, setUserId, setIsAuthenticated, setIsLoading }), []);
  useEffect(() => { void restoreInto(state); }, [state]);
  return { isAuthenticated, isLoading, user, token, userId, state };
}

function useAuthActions(state: AuthStateAccess, userId: number | null) {
  const login = (newToken: string, newUserId: number, userData?: UserDTO) => loginAction(state, newToken, newUserId, userData);
  const loginWithCredentials = (email: string, password: string) => credentialLoginAction(state, email, password);
  const loginWithSso = (username: string, password: string) => ssoLoginAction(state, username, password);
  const loginWithPhone = (phone: string, authCode: string) => phoneLoginAction(state, phone, authCode);
  const register = (email: string, password: string, referrerId?: number) => registerAction(email, password, referrerId);
  const registerWithSso = (username: string, password: string) => ssoRegisterAction(username, password);
  const logout = () => clearAuthStateFor(state);
  const refreshUser = () => refreshUserAction(state, userId);
  return { login, loginWithCredentials, loginWithSso, loginWithPhone, register, registerWithSso, logout, refreshUser };
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const { isAuthenticated, isLoading, user, token, userId, state } = useAuthState();
  const actions = useAuthActions(state, userId);
  return (
    <AuthContext.Provider value={{ isAuthenticated, isLoading, user, token, userId, ...actions, getAuthCode: requestAuthCode, forgotPassword: requestPasswordReset }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (context === undefined) throw new Error('useAuth must be used within an AuthProvider');
  return context;
}
