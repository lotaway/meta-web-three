<script lang="ts" setup>
import { useI18n } from 'vue-i18n'
import { reactive, ref, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { useUserStore } from '@/stores/user';
import { isvalidUsername } from '@/utils/validate';
import { type FormInstance, type FormRules } from 'element-plus'

const { t } = useI18n()
const router = useRouter()
const userStore = useUserStore()

const loginFormRef = ref<FormInstance>()

const loginForm = reactive({
  username: '',
  password: '',
})

const loginRules = reactive<FormRules<typeof loginForm>>({
  username: [{ required: true, trigger: 'blur', validator: validateUsername }],
  password: [{ required: true, trigger: 'blur', validator: validatePass }]
})

const loading = ref(false)
function validateUsername(rule: unknown, value: string, callback: (error?: Error) => void) {
  if (!isvalidUsername(value)) {
    callback(new Error(t('common.invalidUsername')))
  } else {
    callback()
  }
};

function validatePass(rule: unknown, value: string, callback: (error?: Error) => void) {
  if (value.length < 3) {
    callback(new Error(t('common.passwordMinLength')))
  } else {
    callback()
  }
};

onMounted(() => {
  loginForm.username = userStore.userInfo.username
  if (loginForm.username === undefined || loginForm.username == null || loginForm.username === '') {
    loginForm.username = 'admin';
  }
})

const submitLogin = async () => {
  loading.value = true
  try {
    await userStore.userLogin({
      username: loginForm.username.trim(),
      password: loginForm.password
    })
    router.push({ path: '/' })
  }
  catch (error: unknown) {
    console.error('Admin login failed', error)
  } finally {
    loading.value = false
  }
}

const handleLogin = () => {
  loginFormRef.value?.validate(async (valid) => {
    if (!valid) return
    await submitLogin()
  })
}
</script>

<template>
  <div>
    <el-card class="login-form-layout">
      <el-form autoComplete="on" :model="loginForm" :rules="loginRules" ref="loginFormRef" label-position="left">
        <el-form-item prop="username">
          <el-input name="username" type="text" v-model="loginForm.username" autoComplete="on" :placeholder="t('common.enterUsername')">
            <template #prefix>
              <span>
                <svg-icon icon-class="user" class="color-main"></svg-icon>
              </span>
            </template>
          </el-input>
        </el-form-item>
        <el-form-item prop="password">
          <el-input name="password" @keyup.enter="handleLogin" v-model="loginForm.password" autoComplete="on"
            show-password :placeholder="t('common.enterPassword')">
            <template #prefix>
              <span>
                <svg-icon icon-class="password" class="color-main"></svg-icon>
              </span>
            </template>
          </el-input>
        </el-form-item>
        <el-form-item style="margin-bottom: 12px;text-align: center">
          <el-button style="width: 45%" type="primary" :loading="loading" @click="handleLogin">
            {{ t('common.login') }}
          </el-button>
        </el-form-item>
        <el-form-item style="margin-bottom: 0;text-align: center">
          <el-button link type="primary" @click="router.push({ path: '/register' })">
            {{ t('common.devRegister') }}
          </el-button>
        </el-form-item>
      </el-form>
    </el-card>
  </div>
</template>

<style scoped>
.login-form-layout {
  position: absolute;
  left: 0;
  right: 0;
  width: min(360px, calc(100vw - 32px));
  margin: clamp(24px, 14vh, 140px) auto;
  border-top: 10px solid #409EFF;
}

.login-title {
  text-align: center;
}

.login-center-layout {
  background: #409EFF;
  width: auto;
  height: auto;
  max-width: 100%;
  max-height: 100%;
  margin-top: 200px;
}
</style>
