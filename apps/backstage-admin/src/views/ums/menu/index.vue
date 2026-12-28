<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, watch } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Tickets } from '@element-plus/icons-vue'
import { getMenuListByParentIdAPI, deleteMenuByIdAPI, menuUpdateHiddenByIdAPI } from '@/apis/menu.ts'
import type { UmsMenu } from '@/types/menu'
import type { PageParam } from '@/types/common'
import { t } from '@/locales'

const router = useRouter()
const route = useRoute()

const i18n = (key: string) => t(`menu.${key}`)

const listQuery = ref<PageParam>({
  pageNum: 1,
  pageSize: 10
})
const list = ref<UmsMenu[]>([])
const parentId = ref(0)
const total = ref<number>()
const listLoading = ref(true)
let disposed = false
let listRequestId = 0
const resetParentId = () => {
  listQuery.value.pageNum = 1
  const routeId = Array.isArray(route.query.parentId) ? route.query.parentId[0] : route.query.parentId
  const id = typeof routeId === 'string' && /^\\d+$/.test(routeId) ? Number(routeId) : 0
  parentId.value = Number.isSafeInteger(id) && id > 0 ? id : 0
}
const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  const params = { ...listQuery.value }
  listLoading.value = true
  try {
    const response = await getMenuListByParentIdAPI(parentId.value, params)
    if (!disposed && requestId === listRequestId) {
      list.value = response.data.list
      total.value = response.data.total
    }
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('Failed to load menu entries:', error)
      ElMessage.error(t('menu.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

onMounted(() => {
  resetParentId()
  getList()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})

const handleAddMenu = () => {
  router.push('/ums/addMenu')
}

const handleSizeChange = (val: number) => {
  listQuery.value.pageNum = 1
  listQuery.value.pageSize = val
  getList()
}

const handleCurrentChange = (val: number) => {
  listQuery.value.pageNum = val
  getList()
}

const handleHiddenChange = async (_value: number, row: UmsMenu) => {
  if (!row.id || !Number.isSafeInteger(row.id) || row.id <= 0) return
  try {
    await menuUpdateHiddenByIdAPI(row.id, { hidden: row.hidden })
    ElMessage.success(i18n('updateSuccess'))
  } catch (error: unknown) {
    console.error('Failed to update menu visibility:', error)
    ElMessage.error(t('menu.updateFailed'))
    await getList()
  }
}

const handleShowNextLevel = (index: number, row: UmsMenu) => {
  if (row.id && Number.isSafeInteger(row.id) && row.id > 0) {
    router.push({ path: '/ums/menu', query: { parentId: row.id } })
  }
}

const handleUpdate = (index: number, row: UmsMenu) => {
  if (row.id && Number.isSafeInteger(row.id) && row.id > 0) {
    router.push({ path: '/ums/updateMenu', query: { id: row.id } })
  }
}

const handleDelete = async (_index: number, row: UmsMenu) => {
  if (!row.id || !Number.isSafeInteger(row.id) || row.id <= 0) return
  try {
    await ElMessageBox.confirm(i18n('confirmDeleteMenu'), i18n('prompt'), {
      confirmButtonText: i18n('confirm'),
      cancelButtonText: i18n('cancel'),
      type: 'warning'
    })
    await deleteMenuByIdAPI(row.id)
    ElMessage.success(i18n('deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to delete menu entry:', error)
    ElMessage.error(t('menu.deleteFailed'))
  }
}

watch(() => route.query.parentId, () => {
  resetParentId()
  getList()
})

const getMenuTitle = (title: string) => {
  const translated = t(`menu.${title}`)
  return translated === `menu.${title}` ? title : translated
}

const levelFilter = (value: number) => {
  if (value === 0) {
    return i18n('level1')
  } else if (value === 1) {
    return i18n('level2')
  }
  return ''
}

const disableNextLevel = (value: number) => {
  if (value === 0) {
    return false
  } else {
    return true
  }
}
</script>

<template>
  <div class="app-container">
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ i18n('dataList') }}</span>
      <el-button class="btn-add" @click="handleAddMenu()">
        {{ i18n('add') }}
      </el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="menuTable" style="width: 100%" :data="list" v-loading="listLoading" border>
        <el-table-column :label="i18n('id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column :label="i18n('menuName')" align="center">
          <template #default="scope">{{ getMenuTitle(scope.row.title) }}</template>
        </el-table-column>
        <el-table-column :label="i18n('menuLevel')" width="100" align="center">
          <template #default="scope">{{ levelFilter(scope.row.level) }}</template>
        </el-table-column>
        <el-table-column :label="i18n('frontName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column :label="i18n('frontIcon')" width="100" align="center">
          <template #default="scope"><svg-icon :icon-class="scope.row.icon"></svg-icon></template>
        </el-table-column>
        <el-table-column :label="i18n('isShow')" width="100" align="center">
          <template #default="scope">
            <el-switch @change="handleHiddenChange(scope.$index, scope.row as UmsMenu)" :active-value="0" :inactive-value="1"
              v-model="scope.row.hidden">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column :label="i18n('sort')" width="100" align="center">
          <template #default="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column :label="i18n('setting')" width="120" align="center">
          <template #default="scope">
            <el-button type="primary" size="small" link :disabled="disableNextLevel(scope.row.level)"
              @click="handleShowNextLevel(scope.$index, scope.row as UmsMenu)">{{ i18n('viewSubLevel') }}
            </el-button>
          </template>
        </el-table-column>
        <el-table-column :label="i18n('operation')" width="200" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleUpdate(scope.$index, scope.row as UmsMenu)">{{ i18n('edit') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as UmsMenu)">{{ i18n('delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" :page-size="listQuery.pageSize" :page-sizes="[10, 15, 20]"
        v-model:current-page="listQuery.pageNum" :total="total">
      </el-pagination>
    </div>
  </div>
</template>

<style scoped></style>
