<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from 'vue'
import { dayjs, ElMessage, ElMessageBox } from 'element-plus'
import { Search, Tickets } from '@element-plus/icons-vue'
import { getAdminListAPI, adminRegisterAPI, adminUpdateByIdAPI, adminUpdateStatusByIdAPI, adminDeleteByIdAPI, getRoleByAdminIdAPI, adminRoleUpdateAPI } from '@/apis/admin.ts'
import { getRoleListAllAPI } from '@/apis/role.ts'
import type { UmsAdmin } from '@/types/admin'
import type { PageParam } from '@/types/common'
import type { UmsRole } from '@/types/role'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const listQuery = ref<PageParam>({
  pageNum: 1,
  pageSize: 10,
  keyword: ''
})
const list = ref<UmsAdmin[]>([])
const allRoleList = ref<UmsRole[]>([])
const listLoading = ref(true)
const total = ref(0)
let listRequestId = 0
let roleRequestId = 0
let disposed = false
const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  const query = { ...listQuery.value }
  listLoading.value = true
  try {
    const res = await getAdminListAPI(query)
    if (disposed || requestId !== listRequestId) return
    list.value = res.data.list
    total.value = res.data.total
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load admin list:', error)
    ElMessage.error(t('ums.adminManagement.loadListFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}
const getAllRoleList = async () => {
  try {
    const response = await getRoleListAllAPI()
    if (!disposed) allRoleList.value = response.data
  } catch (error: unknown) {
    console.error('Failed to load role list:', error)
    ElMessage.error(t('ums.adminManagement.loadRoleListFailed'))
  }
}

onMounted(() => {
  getList()
  getAllRoleList()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  roleRequestId += 1
})

const admin = ref<UmsAdmin>({
  username: '',
  password: '',
  status: 1
})
const dialogVisible = ref(false)
const isEdit = ref(false)

const allocDialogVisible = ref(false)
const allocAdminId = ref<number>()
const allocRoleIds = ref<number[]>([])

const getRoleListByAdmin = async (adminId: number) => {
  const requestId = ++roleRequestId
  try {
    const res = await getRoleByAdminIdAPI(adminId)
    if (disposed || requestId !== roleRequestId) return
    allocRoleIds.value = res.data.flatMap(item => {
      const id = item.id
      return typeof id === 'number' && Number.isSafeInteger(id) && id > 0 ? [id] : []
    })
  } catch (error: unknown) {
    if (disposed || requestId !== roleRequestId) return
    console.error('Failed to load admin role list:', error)
    ElMessage.error(t('ums.adminManagement.loadAdminRolesFailed'))
  }
}

const handleResetSearch = () => {
  listQuery.value.pageNum = 1
  listQuery.value.keyword = ''
  getList()
}

const handleSearchList = () => {
  listQuery.value.pageNum = 1
  getList()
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

const handleAdd = () => {
  dialogVisible.value = true
  isEdit.value = false
  admin.value = {
    username: '',
    password: '',
    status: 1
  }
}

const handleStatusChange = async (_index: number, row: UmsAdmin) => {
  const adminId = row.id
  if (typeof adminId !== 'number' || !Number.isSafeInteger(adminId) || adminId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    await getList()
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmChangeStatus'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm admin status change:', error)
      ElMessage.error(t('ums.adminManagement.statusUpdateFailed'))
    }
    await getList()
    return
  }
  try {
    await adminUpdateStatusByIdAPI(adminId, { status: row.status })
    ElMessage.success(t('message.modifySuccess'))
  } catch (error: unknown) {
    console.error('Failed to update admin status:', error)
    ElMessage.error(t('ums.adminManagement.statusUpdateFailed'))
  } finally {
    await getList()
  }
}

const handleDelete = async (_index: number, row: UmsAdmin) => {
  const adminId = row.id
  if (typeof adminId !== 'number' || !Number.isSafeInteger(adminId) || adminId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteUser'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm admin deletion:', error)
      ElMessage.error(t('ums.adminManagement.deleteFailed'))
    }
    return
  }
  try {
    await adminDeleteByIdAPI(adminId)
    await getList()
    ElMessage.success(t('common.deleteSuccess'))
  } catch (error: unknown) {
    console.error('Failed to delete admin:', error)
    ElMessage.error(t('ums.adminManagement.deleteFailed'))
  }
}

const handleUpdate = (_index: number, row: UmsAdmin) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  dialogVisible.value = true
  isEdit.value = true
  admin.value = Object.assign({}, row)
}

const confirmAdminAction = async () => {
  await ElMessageBox.confirm(t('dialog.confirmAction'), t('dialog.title'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
}

const saveAdmin = async () => {
  if (isEdit.value) {
    const adminId = admin.value.id
    if (typeof adminId !== 'number' || !Number.isSafeInteger(adminId) || adminId <= 0) throw new Error(t('message.operationFailed'))
    await adminUpdateByIdAPI(adminId, admin.value)
    ElMessage.success(t('message.modifySuccess'))
    return
  }
  await adminRegisterAPI(admin.value)
  ElMessage.success(t('message.operationSuccess'))
}

const handleDialogConfirm = async () => {
  try {
    await confirmAdminAction()
    await saveAdmin()
    dialogVisible.value = false
    getList()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to perform operation:', error)
    ElMessage.error(t('ums.adminManagement.saveFailed'))
  }
}

const handleAllocDialogConfirm = async () => {
  try {
    await ElMessageBox.confirm(t('dialog.confirmAction'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    const adminId = allocAdminId.value
    if (typeof adminId !== 'number' || !Number.isSafeInteger(adminId) || adminId <= 0) {
      ElMessage.error(t('message.operationFailed'))
      return
    }
    await adminRoleUpdateAPI({ adminId, roleIds: allocRoleIds.value.join(',') })
    ElMessage.success(t('ums.assignSuccess'))
    allocDialogVisible.value = false
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to assign roles:', error)
    ElMessage.error(t('ums.adminManagement.assignRolesFailed'))
  }
}

const handleSelectRole = (_index: number, row: UmsAdmin) => {
  const adminId = row.id
  if (typeof adminId !== 'number' || !Number.isSafeInteger(adminId) || adminId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  allocAdminId.value = adminId
  allocRoleIds.value = []
  allocDialogVisible.value = true
  void getRoleListByAdmin(adminId)
}

const formatDateTime = (time: string) => {
  if (!time) {
    return t('ums.adminManagement.notAvailable')
  }
  return dayjs(time).format('YYYY-MM-DD HH:mm:ss')
}
</script>

<template>
  <div class="app-container">
    <el-card class="filter-container" shadow="never">
      <div>
        <el-icon class="el-icon-middle">
          <Search />
        </el-icon>
        <span>{{ t('role.page.filterSearch') }}</span>
        <el-button style="float: right" @click="handleSearchList()" type="primary" size="default">
          {{ t('role.page.querySearch') }}
        </el-button>
        <el-button style="float: right; margin-right: 15px" @click="handleResetSearch()" size="default">
          {{ t('common.reset') }}
        </el-button>
      </div>
      <div style="margin-top: 15px">
        <el-form :inline="true" :model="listQuery" size="default" label-width="140px">
          <el-form-item :label="t('role.page.inputSearch')">
            <el-input v-model="listQuery.keyword" class="input-width" :placeholder="t('ums.accountName')" clearable></el-input>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleAdd()">
        {{ t('common.add') }}
      </el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="adminTable" :data="list" style="width: 100%;" v-loading="listLoading" border>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.username')" align="center">
          <template #default="scope">{{ scope.row.username }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.nickname')" align="center">
          <template #default="scope">{{ scope.row.nickName }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.email')" align="center">
          <template #default="scope">{{ scope.row.email }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.createdAt')" width="160" align="center">
          <template #default="scope">{{ formatDateTime(scope.row.createTime) }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.adminManagement.lastLogin')" width="160" align="center">
          <template #default="scope">{{ formatDateTime(scope.row.loginTime) }}</template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.status')" width="140" align="center">
          <template #default="scope">
            <el-switch @change="handleStatusChange(scope.$index, scope.row as UmsAdmin)" :active-value="1" :inactive-value="0"
              v-model="scope.row.status">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column :label="t('ums.userManagement.actions')" width="180" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleSelectRole(scope.$index, scope.row as UmsAdmin)">{{ t('ums.assignRoles') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleUpdate(scope.$index, scope.row as UmsAdmin)">
              {{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as UmsAdmin)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" v-model:current-page="listQuery.pageNum"
        :page-size="listQuery.pageSize" :page-sizes="[5, 10, 15]" :total="total">
      </el-pagination>
    </div>
    <el-dialog class="responsive-dialog" v-model="dialogVisible" :title="isEdit ? t('ums.adminManagement.editAdmin') : t('ums.adminManagement.addAdmin')" width="min(640px, calc(100vw - 32px))">
      <el-form :model="admin" label-width="150px" size="default">
        <el-form-item :label="t('ums.userManagement.username')">
          <el-input v-model="admin.username" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item :label="t('ums.userManagement.nickname')">
          <el-input v-model="admin.nickName" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item :label="t('ums.userManagement.email')">
          <el-input v-model="admin.email" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item :label="t('ums.adminManagement.password')" v-if="!isEdit">
          <el-input v-model="admin.password" type="password" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item :label="t('ums.adminManagement.remark')">
          <el-input v-model="admin.note" type="textarea" :rows="5" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item :label="t('ums.adminManagement.enabled')">
          <el-radio-group v-model="admin.status">
            <el-radio :label="1">{{ t('ums.adminManagement.yes') }}</el-radio>
            <el-radio :label="0">{{ t('ums.adminManagement.no') }}</el-radio>
          </el-radio-group>
        </el-form-item>
      </el-form>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="dialogVisible = false" size="default">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleDialogConfirm()" size="default">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
    <el-dialog class="responsive-dialog" :title="t('ums.assignRoles')" v-model="allocDialogVisible" width="min(640px, calc(100vw - 32px))">
      <el-select v-model="allocRoleIds" multiple :placeholder="t('ums.adminManagement.selectRole')" size="default" style="width: 80%">
        <el-option v-for="item in allRoleList" :key="item.id" :label="item.name" :value="item.id!">
        </el-option>
      </el-select>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="allocDialogVisible = false" size="default">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleAllocDialogConfirm()" size="default">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>@media (max-width: 768px) {
  :deep(.responsive-dialog .el-form-item) {
    display: flex;
    flex-direction: column;
    align-items: stretch;
  }

  :deep(.responsive-dialog .el-form-item__label) {
    width: 100% !important;
    text-align: left;
  }

  :deep(.responsive-dialog .el-form-item__content) {
    width: 100%;
    margin-left: 0 !important;
  }

  :deep(.responsive-dialog .el-input),
  :deep(.responsive-dialog .el-select),
  :deep(.responsive-dialog .el-input-number) {
    max-width: 100%;
  }
}
</style>
