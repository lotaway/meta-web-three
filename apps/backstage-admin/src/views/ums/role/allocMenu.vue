<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { ElMessage, ElMessageBox, ElTree } from 'element-plus'
import { getMenuTreeListAPI } from '@/apis/menu'
import { roleListMenuByRoleIdAPI, roleAllocMenuAPI } from '@/apis/role'
import type { UmsMenuNode } from '@/types/menu'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const router = useRouter()
const route = useRoute()

const roleId = ref<number | null>(null)
const loading = ref(false)
const saving = ref(false)
const menuTreeList = ref<UmsMenuNode[]>([])
const treeRef = ref<InstanceType<typeof ElTree>>()
const defaultProps = {
  children: 'children',
  label: 'title'
}
const isValidId = (id: unknown): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const parseRoleId = (value: unknown) => {
  const id = Number(Array.isArray(value) ? value[0] : value)
  return isValidId(id) ? id : null
}

const treeList = async () => {
  const res = await getMenuTreeListAPI()
  menuTreeList.value = res.data ?? []
}
const getRoleMenu = async () => {
  if (!isValidId(roleId.value)) return
  const res = await roleListMenuByRoleIdAPI(roleId.value)
  const checkedMenuIds = (res.data ?? []).flatMap(item =>
    item.parentId !== 0 && isValidId(item.id) ? [item.id] : []
  )
  treeRef.value?.setCheckedKeys(checkedMenuIds)
}

onMounted(async () => {
  const id = parseRoleId(route.query.roleId)
  if (!id) {
    ElMessage.error(t('message.operationFailed'))
    router.back()
    return
  }
  roleId.value = id
  loading.value = true
  try {
    await treeList()
    await getRoleMenu()
  } catch (error: unknown) {
    console.error('Failed to load role menu allocation:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    loading.value = false
  }
})

const collectMenuIds = () => {
  const checkedNodes = (treeRef.value?.getCheckedNodes() ?? []) as Array<{ id?: unknown; parentId?: unknown }>
  const checkedMenuIds = new Set<number>()
  checkedNodes.forEach(item => {
    if (!isValidId(item.id)) return
    checkedMenuIds.add(item.id)
    if (isValidId(item.parentId)) checkedMenuIds.add(item.parentId)
  })
  return Array.from(checkedMenuIds).join(',')
}

const confirmAllocMenu = async () => {
  await ElMessageBox.confirm(t('dialog.confirmAssignMenu'), t('dialog.title'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
}

const handleSave = async () => {
  const currentRoleId = roleId.value
  if (saving.value || !isValidId(currentRoleId)) return
  saving.value = true
  try {
    await confirmAllocMenu()
    await roleAllocMenuAPI({ roleId: currentRoleId, menuIds: collectMenuIds() })
    ElMessage.success(t('message.operationSuccess'))
    router.back()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to assign role menus:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    saving.value = false
  }
}

const handleClear = () => treeRef.value?.setCheckedKeys([])
</script>

<template>
  <el-card class="form-container" shadow="never" v-loading="loading">
    <el-tree ref="treeRef" :data="menuTreeList" show-checkbox default-expand-all node-key="id" :props="defaultProps"
      highlight-current>
    </el-tree>
    <div style="margin-top: 20px" align="center">
      <el-button type="primary" :loading="saving" :disabled="loading" @click="handleSave">{{ t('common.save') }}</el-button>
      <el-button :disabled="loading || saving" @click="handleClear">{{ t('ums.clear') }}</el-button>
    </div>
  </el-card>
</template>

<style scoped></style>
