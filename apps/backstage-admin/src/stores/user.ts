import { defineStore } from 'pinia'
import { getAdminInfoAPI, adminLoginAPI, adminLogoutAPI } from '@/apis/admin'
import { ref, type Ref } from 'vue'
import type { LoginParam, UserInfo } from '@/types/admin'
import { USER_PERSIST_KEY, purgePersistedPassword } from '@/utils/user-storage'

const createEmptyUserInfo = (): UserInfo => ({
  username: '',
  avatar: '',
  roles: [],
  token: '',
  menus: [],
})

const clearUserSession = (userInfo: Ref<UserInfo>) => {
  userInfo.value.token = ''
  userInfo.value.roles = []
  userInfo.value.menus = []
  userInfo.value.avatar = ''
}

async function fetchUserInfo(userInfo: Ref<UserInfo>) {
  const res = await getAdminInfoAPI()
  if (res.data.roles && res.data.roles.length > 0) {
    userInfo.value.roles = res.data.roles
  } else {
    throw new Error('No role assigned to this user. Please assign a role first.')
  }
  userInfo.value.menus = res.data.menus
  userInfo.value.avatar = res.data.icon
}

async function loginUser(userInfo: Ref<UserInfo>, loginParam: LoginParam) {
  try {
    const res = await adminLoginAPI(loginParam)
    userInfo.value.token = res.data.tokenHead + res.data.token
    userInfo.value.username = loginParam.username
    await fetchUserInfo(userInfo)
  } catch (error: unknown) {
    clearUserSession(userInfo)
    throw error
  }
}

async function logoutUser(userInfo: Ref<UserInfo>) {
  await adminLogoutAPI()
  userInfo.value.token = ''
  userInfo.value.roles = []
}

export const useUserStore = defineStore(
  'user',
  () => {
    const userInfo = ref<UserInfo>(createEmptyUserInfo())
    return {
      userInfo,
      userLogin: (loginParam: LoginParam) => loginUser(userInfo, loginParam),
      getUserInfo: () => fetchUserInfo(userInfo),
      userLogout: () => logoutUser(userInfo),
      fedLogout: () => { userInfo.value.token = '' },
    }
  },
  {
    persist: {
      key: USER_PERSIST_KEY,
      pick: [
        'userInfo.username',
        'userInfo.avatar',
        'userInfo.roles',
        'userInfo.token',
        'userInfo.menus',
      ],
      beforeHydrate: () => {
        if (typeof localStorage !== 'undefined') purgePersistedPassword(localStorage)
      },
    },
  },
)
