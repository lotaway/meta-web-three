<script lang="ts" setup>
import { ref, reactive, onMounted, onBeforeUnmount, computed } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage, ElMessageBox, type FormInstance, type FormRules } from 'element-plus'
import { getMenuListByParentIdAPI, menuCreateAPI, updateMenu, getMenuByIdAPI } from '@/apis/menu.ts'
import type { UmsMenu } from '@/types/menu'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()
const route = useRoute()
const router = useRouter()
const props = defineProps({
  isEdit: {
    type: Boolean,
    default: false
  }
})
const defaultMenu: UmsMenu = {
  title: '',
  parentId: 0,
  name: '',
  icon: '',
  hidden: 0,
  sort: 0
}
const menu = ref(Object.assign({}, defaultMenu))
const menuId = computed(() => {
  const value = route.query.id
  if (typeof value !== 'string' || !/^\d+$/.test(value)) return null
  const id = Number(value)
  return Number.isSafeInteger(id) && id > 0 ? id : null
})
let disposed = false
let parentListRequestId = 0
const selectMenuList = ref<UmsMenu[]>([])
const menuFromRef = ref<FormInstance>()
const rules = reactive<FormRules>({
  title: [
    { required: true, message: t('ums.validationTitleRequired'), trigger: 'blur' },
    { min: 2, max: 140, message: t('ums.validationLength'), trigger: 'blur' }
  ],
  name: [
    { required: true, message: t('ums.validationNameRequired'), trigger: 'blur' },
    { min: 2, max: 140, message: t('ums.validationLength'), trigger: 'blur' }
  ],
  icon: [
    { required: true, message: t('ums.validationIconRequired'), trigger: 'blur' },
    { min: 2, max: 140, message: t('ums.validationLength'), trigger: 'blur' }
  ]
})
const getSelectMenuList = async () => {
  if (disposed) return
  const requestId = ++parentListRequestId
  try {
    const res = await getMenuListByParentIdAPI(0, { pageSize: 100, pageNum: 1 })
    if (disposed || requestId !== parentListRequestId) return
    const menus = res.data.list.filter(item =>
      typeof item.id === 'number' && Number.isSafeInteger(item.id) && item.id > 0
    )
    selectMenuList.value = [{ ...defaultMenu, id: 0, title: t('ums.noParentMenu') }, ...menus]
  } catch (error: unknown) {
    if (disposed || requestId !== parentListRequestId) return
    console.error('Failed to load parent menus:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const loadMenuDetail = async (id: number) => {
  const [menuResponse] = await Promise.all([getMenuByIdAPI(id), getSelectMenuList()])
  if (!disposed) menu.value = menuResponse.data
}

const handleMenuLoadError = (error: unknown) => {
  if (disposed) return
  console.error('Failed to load menu detail:', error)
  ElMessage.error(t('message.operationFailed'))
  router.back()
}

onMounted(async () => {
  if (!props.isEdit) {
    menu.value = { ...defaultMenu }
    await getSelectMenuList()
    return
  }
  const id = menuId.value
  if (!id) {
    ElMessage.error(t('message.operationFailed'))
    router.back()
    return
  }
  try {
    await loadMenuDetail(id)
  } catch (error: unknown) {
    handleMenuLoadError(error)
  }
})

onBeforeUnmount(() => {
  disposed = true
  parentListRequestId += 1
})

const saveMenu = async () => {
  if (props.isEdit) {
    const id = menuId.value
    if (!id) throw new Error(t('message.operationFailed'))
    await updateMenu(id, menu.value)
    menuFromRef.value?.resetFields()
    return t('message.modifySuccess')
  }
  await menuCreateAPI(menu.value)
  menuFromRef.value?.resetFields()
  resetForm()
  return t('message.createSuccess')
}

const confirmMenuSubmit = async () => {
  try {
    await ElMessageBox.confirm(t('dialog.confirmSubmit'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    return true
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return false
    console.error('Failed to confirm menu submission:', error)
    ElMessage.error(t('message.operationFailed'))
    return false
  }
}

const onSubmit = async () => {
  if (!menuFromRef.value) return
  const valid = await menuFromRef.value.validate().catch(() => false)
  if (!valid) {
    ElMessage.error(t('ums.validationFailed'))
    return
  }
  if (!(await confirmMenuSubmit())) return
  try {
    ElMessage.success(await saveMenu())
    router.back()
  } catch (error: unknown) {
    console.error('Failed to save menu:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const resetForm = () => {
  menuFromRef.value?.resetFields()
  menu.value = { ...defaultMenu }
  void getSelectMenuList()
}
</script>

<template>
  <el-card class="form-container" shadow="never">
    <el-form :model="menu" :rules="rules" ref="menuFromRef" label-width="150px">
      <el-form-item :label="t('ums.menuName')" prop="title">
        <el-input v-model="menu.title"></el-input>
      </el-form-item>
      <el-form-item :label="t('ums.parentMenu')">
        <el-select v-model="menu.parentId" :placeholder="t('ums.selectMenu')">
          <el-option v-for="item in selectMenuList" :key="item.id" :label="item.title" :value="item.id!">
          </el-option>
        </el-select>
      </el-form-item>
      <el-form-item :label="t('ums.frontName')" prop="name">
        <el-input v-model="menu.name"></el-input>
      </el-form-item>
      <el-form-item :label="t('ums.frontIcon')" prop="icon">
        <el-input v-model="menu.icon" style="width: 80%"></el-input>
        <svg-icon style="margin-left: 8px" :icon-class="menu.icon"></svg-icon>
      </el-form-item>
      <el-form-item :label="t('product.isDisplay')">
        <el-radio-group v-model="menu.hidden">
          <el-radio :label="0">{{ t('role.page.yes') }}</el-radio>
          <el-radio :label="1">{{ t('role.page.no') }}</el-radio>
        </el-radio-group>
      </el-form-item>
      <el-form-item :label="t('product.sort')">
        <el-input v-model="menu.sort"></el-input>
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="onSubmit()">{{ t('common.submit') }}</el-button>
        <el-button v-if="!props.isEdit" @click="resetForm()">{{ t('common.reset') }}</el-button>
      </el-form-item>
    </el-form>
  </el-card>
</template>

<style scoped></style>
