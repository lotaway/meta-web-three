<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, watch } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Tickets } from '@element-plus/icons-vue'
import { getProductCategoryListAPI, productCategoryDeleteByIdAPI, productCategoryUpdateShowStatusAPI, productCategoryUpdateNavStatusAPI } from '@/apis/productCate'
import type { PmsProductCategory } from '@/types/productCate'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const router = useRouter()
const route = useRoute()

const parentId = ref(0)
const listQuery = ref({
  pageNum: 1,
  pageSize: 10
})
const list = ref<PmsProductCategory[]>([])
const total = ref(0)
const listLoading = ref(true)
let listRequestId = 0
let disposed = false
const resetParentId = () => {
  listQuery.value.pageNum = 1
  if (route.query.parentId != null) {
    parentId.value = Number(route.query.parentId)
  } else {
    parentId.value = 0
  }
}
const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  const categoryParentId = parentId.value
  const query = { ...listQuery.value }
  listLoading.value = true
  try {
    const res = await getProductCategoryListAPI(categoryParentId, query)
    if (disposed || requestId !== listRequestId) return
    list.value = res.data.list
    total.value = res.data.total
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load product categories:', error)
    ElMessage.error(t('message.operationFailed'))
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

watch(() => route.query, () => {
  resetParentId()
  getList()
})

const handleAddProductCate = () => {
  router.push('/pms/addProductCate')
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

const handleNavStatusChange = async (row: PmsProductCategory) => {
  const navStatus = row.navStatus
  try {
    await productCategoryUpdateNavStatusAPI({ ids: String(row.id), navStatus })
    ElMessage.success(t('message.modifySuccess'))
  } catch (error: unknown) {
    console.error('Failed to update category navigation status:', error)
    row.navStatus = navStatus === 1 ? 0 : 1
    ElMessage.error(t('message.modifyFailed'))
  }
}

const handleShowStatusChange = async (row: PmsProductCategory) => {
  const showStatus = row.showStatus
  try {
    await productCategoryUpdateShowStatusAPI({ ids: String(row.id), showStatus })
    ElMessage.success(t('message.modifySuccess'))
  } catch (error: unknown) {
    console.error('Failed to update category visibility:', error)
    row.showStatus = showStatus === 1 ? 0 : 1
    ElMessage.error(t('message.modifyFailed'))
  }
}

const handleShowNextLevel = (index: number, row: PmsProductCategory) => {
  router.push({ path: '/pms/productCate', query: { parentId: row.id } })
}

const handleUpdate = (index: number, row: PmsProductCategory) => {
  router.push({ path: '/pms/updateProductCate', query: { id: row.id } })
}

const handleDelete = async (row: PmsProductCategory) => {
  const categoryId = row.id
  if (typeof categoryId !== 'number' || !Number.isSafeInteger(categoryId) || categoryId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteCategory'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to confirm category deletion:', error)
    ElMessage.error(t('message.deleteFailed'))
    return
  }
  try {
    await productCategoryDeleteByIdAPI(categoryId)
    ElMessage.success(t('message.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    console.error('Failed to delete product category:', error)
    ElMessage.error(t('message.deleteFailed'))
  }
}

const levelFilter = (value: number) => {
  if (value === 0) {
    return t('menu.level1')
  } else if (value === 1) {
    return t('menu.level2')
  }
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
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleAddProductCate()">
        {{ t('common.add') }}
      </el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="productCateTable" style="width: 100%" :data="list" v-loading="listLoading" border>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column :label="t('product.categoryName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column :label="t('product.categoryLevel')" width="100" align="center">
          <template #default="scope">{{ levelFilter(scope.row.level) }}</template>
        </el-table-column>
        <el-table-column :label="t('product.productCount')" width="100" align="center">
          <template #default="scope">{{ scope.row.productCount }}</template>
        </el-table-column>
        <el-table-column :label="t('product.quantityUnit')" width="100" align="center">
          <template #default="scope">{{ scope.row.productUnit }}</template>
        </el-table-column>
        <el-table-column :label="t('product.showInNav')" width="100" align="center">
          <template #default="scope">
            <el-switch @change="handleNavStatusChange(scope.row as PmsProductCategory)" :active-value="1" :inactive-value="0"
              v-model="scope.row.navStatus">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.isDisplay')" width="100" align="center">
          <template #default="scope">
            <el-switch @change="handleShowStatusChange(scope.row as PmsProductCategory)" :active-value="1" :inactive-value="0"
              v-model="scope.row.showStatus">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.sort')" width="100" align="center">
          <template #default="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column :label="t('product.settings')" width="200" align="center">
          <template #default="scope">
            <el-button size="small" :disabled="disableNextLevel(scope.row.level)"
              @click="handleShowNextLevel(scope.$index, scope.row as PmsProductCategory)">{{ t('product.viewChildren') }}
            </el-button>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.operation')" width="200" align="center">
          <template #default="scope">
            <el-button size="small" @click="handleUpdate(scope.$index, scope.row as PmsProductCategory)">{{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="danger" @click="handleDelete(scope.row as PmsProductCategory)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" :page-size="listQuery.pageSize" :page-sizes="[5, 10, 15]"
        v-model:current-page="listQuery.pageNum" :total="total">
      </el-pagination>
    </div>
  </div>
</template>

<style scoped></style>
