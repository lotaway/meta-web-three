import { defineStore } from 'pinia'
import { getAdminInfoAPI, adminLoginAPI, adminLogoutAPI } from '@/apis/admin'
import { ref } from 'vue'
import type { LoginParam, UserInfo } from '@/types/admin'
import { USER_PERSIST_KEY, purgePersistedPassword } from '@/utils/user-storage'

export const useUserStore = defineStore(
  'user',
  () => {
    const userInfo = ref<UserInfo>({
      username: '',
      avatar: '',
      roles: [],
      token: '',
      menus: [],
    })

    const userLogin = async (loginParam: LoginParam) => {
      try {
        const res = await adminLoginAPI(loginParam)
        userInfo.value.token = res.data.tokenHead + res.data.token
        userInfo.value.username = loginParam.username
        await getUserInfo()
      } catch (error: unknown) {
        userInfo.value.token = ''
        userInfo.value.roles = []
        userInfo.value.menus = []
        userInfo.value.avatar = ''
        throw error
      }
    }

    const getUserInfo = async () => {
      const res = await getAdminInfoAPI()
      if (res.data.roles && res.data.roles.length > 0) {
        userInfo.value.roles = res.data.roles
      } else {
        throw new Error('No role assigned to this user. Please assign a role first.')
      }
      userInfo.value.menus = res.data.menus
      userInfo.value.avatar = res.data.icon
    }

    const userLogout = async () => {
      await adminLogoutAPI()
      userInfo.value.token = ''
      userInfo.value.roles = []
    }

    const fedLogout = () => {
      userInfo.value.token = ''
    }

    return {
      userInfo,
      userLogin,
      getUserInfo,
      userLogout,
      fedLogout,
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
