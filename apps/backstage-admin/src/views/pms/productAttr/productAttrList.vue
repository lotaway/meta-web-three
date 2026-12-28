<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { getProductAttributeListAPI, productAttributeDeleteByIds } from '@/apis/productAttr'
import { Tickets } from '@element-plus/icons-vue'
import type { PmsProductAttribute } from '@/types/productAttr'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()
const router = useRouter()
const cid = computed(() => {
  const value = router.currentRoute.value.query.cid
  if (typeof value !== 'string') return null
  const id = Number(value)
  return Number.isSafeInteger(id) && id > 0 ? id : null
})
const type = computed(() => {
  const value = router.currentRoute.value.query.type
  if (typeof value !== 'string') return null
  const parsed = Number(value)
  return parsed === 0 || parsed === 1 ? parsed : null
})
const listQuery = ref({
  pageNum: 1,
  pageSize: 5,
  type: type.value ?? 0
})
const list = ref<PmsProductAttribute[]>([])
const total = ref(0)
const listLoading = ref(true)
let disposed = false
let listRequestId = 0
onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})
const getList = async () => {
  if (cid.value === null || type.value === null) {
    ElMessage.warning(t('productAttr.invalidCategory'))
    list.value = []
    total.value = 0
    listLoading.value = false
    return
  }
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getProductAttributeListAPI(cid.value, listQuery.value)
    if (disposed || requestId !== listRequestId) return
    list.value = response.data.list
    total.value = response.data.total
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load product attributes:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}
onMounted(() => {
  getList()
})
const operateType = ref<string>()
const multipleSelection = ref<PmsProductAttribute[]>([])
const operates = computed(() => [{ label: t('common.delete'), value: 'deleteProductAttr' }])
const addProductAttr = () => {
  router.push({ path: '/pms/addProductAttr', query: { cid: router.currentRoute.value.query.cid, type: router.currentRoute.value.query.type } })
}
const handleSelectionChange = (val: PmsProductAttribute[]) => {
  multipleSelection.value = val
}
const handleBatchOperate = async () => {
  if (multipleSelection.value.length < 1) {
    ElMessage.warning(t('message.selectOneRecord'))
    return
  }
  if (operateType.value !== 'deleteProductAttr') {
    ElMessage.warning(t('message.selectOperationType'))
    return
  }
  const ids = multipleSelection.value.flatMap(item => {
    const id = item.id
    return typeof id === 'number' && Number.isSafeInteger(id) && id > 0 ? [id] : []
  })
  if (ids.length !== multipleSelection.value.length) {
    ElMessage.warning(t('productAttr.invalidAttributeId'))
    return
  }
  await handleDeleteProductAttr(ids)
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
const handleUpdate = (_index: number, row: PmsProductAttribute) => {
  const id = row.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
    ElMessage.warning(t('productAttr.invalidAttributeId'))
    return
  }
  router.push({ path: '/pms/updateProductAttr', query: { id } })
}
const handleDeleteProductAttr = async (ids: number[]) => {
  if (!ids.length || ids.some(id => !Number.isSafeInteger(id) || id <= 0)) {
    ElMessage.warning(t('productAttr.invalidAttributeId'))
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteAttribute'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm product attribute deletion:', error)
      ElMessage.error(t('message.operationFailed'))
    }
    return
  }
  try {
    await productAttributeDeleteByIds({ ids: ids.join(',') })
    ElMessage.success(t('common.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    console.error('Failed to delete product attributes:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}
const handleDelete = async (_index: number, row: PmsProductAttribute) => {
  const id = row.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
    ElMessage.warning(t('productAttr.invalidAttributeId'))
    return
  }
  await handleDeleteProductAttr([id])
}
const inputTypeFilter = (value: number) => t(value === 1 ? 'productAttr.inputTypeSelect' : 'productAttr.inputTypeManual')
const selectTypeFilter = (value: number) => {
  if (value === 1) return t('productAttr.selectTypeSingle')
  if (value === 2) return t('productAttr.selectTypeMultiple')
  return t('productAttr.selectTypeUnique')
}
</script>

<template>
  <div class="app-container">
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="addProductAttr()">
        {{ t('common.add') }}
      </el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="productAttrTable" :data="list" style="width: 100%" @selection-change="handleSelectionChange"
        v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column  :label="t('productAttr.attributeName')" width="140" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column  :label="t('productAttr.productType')" width="140" align="center">
          <template>{{ $route.query.cname }}</template>
        </el-table-column>
        <el-table-column  :label="t('productAttr.selectability')" width="120" align="center">
          <template #default="scope">{{ selectTypeFilter(scope.row.selectType) }}</template>
        </el-table-column>
        <el-table-column  :label="t('productAttr.inputMethod')" width="150" align="center">
          <template #default="scope">{{ inputTypeFilter(scope.row.inputType) }}</template>
        </el-table-column>
        <el-table-column  :label="t('productAttr.selectableValues')" align="center">
          <template #default="scope">{{ scope.row.inputList }}</template>
        </el-table-column>
        <el-table-column  :label="t('productAttr.sort')" width="100" align="center">
          <template #default="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column  :label="t('productAttr.actions')" width="200" align="center">
          <template #default="scope">
            <el-button size="small" @click="handleUpdate(scope.$index, scope.row as PmsProductAttribute)">{{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="danger" @click="handleDelete(scope.$index, scope.row as PmsProductAttribute)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="batch-operate-container">
      <el-select v-model="operateType"  :placeholder="t('promotion.batchOperation')">
        <el-option v-for="item in operates" :key="item.value" :label="item.label" :value="item.value">
        </el-option>
      </el-select>
      <el-button style="margin-left: 20px" class="search-button" @click="handleBatchOperate()" type="primary">
        {{ t('common.confirm') }}
      </el-button>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" :page-size="listQuery.pageSize" :page-sizes="[5, 10, 15]"
        v-model:current-page="listQuery.pageNum" :total="total">
      </el-pagination>
    </div>
  </div>
</template>

<style rel="stylesheet/scss" lang="scss" scoped></style>
