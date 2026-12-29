<template>
  <div class="member-level-container">
    <el-card class="filter-card">
      <el-form :inline="true" :model="listQuery">
        <el-form-item :label="t('ums.levelName')">
          <el-input v-model="listQuery.name" :placeholder="t('ums.enterLevelName')" clearable @keyup.enter="handleSearch" />
        </el-form-item>
        <el-form-item :label="t('ums.defaultLevel')">
          <el-select v-model="listQuery.defaultStatus" :placeholder="t('common.selectPlaceholder')" clearable>
            <el-option :label="t('role.page.yes')" :value="1" />
            <el-option :label="t('role.page.no')" :value="0" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleSearch">{{ t('common.query') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <div class="toolbar">
        <el-button type="primary" @click="handleAdd">{{ t('ums.addLevel') }}</el-button>
      </div>

      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column prop="id" :label="t('common.id')" width="80" />
        <el-table-column prop="name" :label="t('ums.levelName')" width="120" />
        <el-table-column prop="growthPoint" :label="t('ums.growthRequired')" width="120" />
        <el-table-column prop="defaultStatus" :label="t('ums.defaultLevel')" width="100">
          <template #default="{ row }">
            <el-tag :type="row.defaultStatus === 1 ? 'success' : 'info'">
              {{ row.defaultStatus === 1 ? t('role.page.yes') : t('role.page.no') }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="freeFreightPoint"  :label="t('ums.freeFreightPoint')" width="120" />
        <el-table-column prop="commentGrowthPoint"  :label="t('ums.commentGrowthPoint')" width="120" />
        <el-table-column  :label="t('ums.privileges')" min-width="200">
          <template #default="{ row }">
            <el-tag v-if="row.priviledgeFreeFreight" size="small" type="success">{{ t('ums.freeShipping') }}</el-tag>
            <el-tag v-if="row.priviledgeSignIn" size="small" type="success">{{ t('mes.labor.clockIn') }}</el-tag>
            <el-tag v-if="row.priviledgeComment" size="small" type="success">{{ t('ums.comment') }}</el-tag>
            <el-tag v-if="row.priviledgePromotion" size="small" type="success">{{ t('ums.activity') }}</el-tag>
            <el-tag v-if="row.priviledgeMemberPrice" size="small" type="success">{{ t('ums.memberPrice') }}</el-tag>
            <el-tag v-if="row.priviledgeBirthday" size="small" type="success">{{ t('ums.birthday') }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="note"  :label="t('ums.note')" min-width="150" show-overflow-tooltip />
        <el-table-column  :label="t('common.actions')" width="180" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" link @click="handleEdit(row as UmsMemberLevel)">{{ t('common.edit') }}</el-button>
            <el-button type="danger" link @click="handleDelete(row as UmsMemberLevel)">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-dialog v-model="dialogVisible" :title="isEdit ? t('ums.editLevel') : t('ums.addLevel')" width="min(600px, calc(100vw - 32px))">
      <el-form ref="formRef" :model="form" :rules="rules" label-width="120px">
        <el-form-item  :label="t('ums.levelName')" prop="name">
          <el-input v-model="form.name"  :placeholder="t('ums.enterLevelName')" />
        </el-form-item>
        <el-form-item  :label="t('ums.growthRequired')" prop="growthPoint">
          <el-input-number v-model="form.growthPoint" :min="0" :max="999999" />
        </el-form-item>
        <el-form-item  :label="t('ums.defaultLevel')" prop="defaultStatus">
          <el-radio-group v-model="form.defaultStatus">
            <el-radio :value="1">{{ t('role.page.yes') }}</el-radio>
            <el-radio :value="0">{{ t('role.page.no') }}</el-radio>
          </el-radio-group>
        </el-form-item>
        <el-form-item label="免运费标准" prop="freeFreightPoint">
          <el-input-number v-model="form.freeFreightPoint" :min="0" :precision="2" />
        </el-form-item>
        <el-form-item label="评价成长值" prop="commentGrowthPoint">
          <el-input-number v-model="form.commentGrowthPoint" :min="0" />
        </el-form-item>
        <el-divider>{{ t('ums.privileges') }}</el-divider>
        <el-form-item  :label="t('ums.freeShippingPrivilege')">
          <el-switch v-model="form.priviledgeFreeFreight" :active-value="1" :inactive-value="0" />
        </el-form-item>
        <el-form-item  :label="t('ums.signInPrivilege')">
          <el-switch v-model="form.priviledgeSignIn" :active-value="1" :inactive-value="0" />
        </el-form-item>
        <el-form-item  :label="t('ums.commentPrivilege')">
          <el-switch v-model="form.priviledgeComment" :active-value="1" :inactive-value="0" />
        </el-form-item>
        <el-form-item  :label="t('ums.activityPrivilege')">
          <el-switch v-model="form.priviledgePromotion" :active-value="1" :inactive-value="0" />
        </el-form-item>
        <el-form-item  :label="t('ums.memberPricePrivilege')">
          <el-switch v-model="form.priviledgeMemberPrice" :active-value="1" :inactive-value="0" />
        </el-form-item>
        <el-form-item  :label="t('ums.birthdayPrivilege')">
          <el-switch v-model="form.priviledgeBirthday" :active-value="1" :inactive-value="0" />
        </el-form-item>
        <el-form-item label="备注">
          <el-input v-model="form.note" type="textarea" :rows="3"  :placeholder="t('ums.enterNote')" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="submitLoading" @click="handleSubmit">{{ t('common.confirm') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, reactive, onMounted } from 'vue'
import { ElMessage, ElMessageBox, type FormInstance } from 'element-plus'
import {
  getMemberLevelListAPI,
  createMemberLevelAPI,
  updateMemberLevelAPI,
  deleteMemberLevelAPI,
} from '@/apis/memberLevel'
import type { UmsMemberLevel } from '@/types/memberLevel'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const listQuery = ref<{
  name: string
  defaultStatus: number | undefined
}>({
  name: '',
  defaultStatus: undefined,
})

const list = ref<UmsMemberLevel[]>([])
const listLoading = ref(false)

const dialogVisible = ref(false)
const submitLoading = ref(false)
const isEdit = ref(false)
const formRef = ref<FormInstance>()

const form = reactive<UmsMemberLevel>({
  name: '',
  growthPoint: 0,
  defaultStatus: 0,
  freeFreightPoint: 0,
  commentGrowthPoint: 0,
  priviledgeFreeFreight: 0,
  priviledgeSignIn: 0,
  priviledgeComment: 0,
  priviledgePromotion: 0,
  priviledgeMemberPrice: 0,
  priviledgeBirthday: 0,
  note: '',
})

const rules = computed(() => ({
  name: [{ required: true, message: t('ums.levelNameRequired'), trigger: 'blur' }],
  growthPoint: [{ required: true, message: t('ums.growthPointRequired'), trigger: 'blur' }],
}))

const getList = async () => {
  listLoading.value = true
  try {
    const res = await getMemberLevelListAPI({
      defaultStatus: listQuery.value.defaultStatus,
    })
    let data = res.data || []

    if (listQuery.value.name) {
      data = data.filter((item) => item.name.includes(listQuery.value.name))
    }
    list.value = data
  } catch (error) {
    console.error('Failed to load member level list:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    listLoading.value = false
  }
}

const handleSearch = () => {
  getList()
}

const handleReset = () => {
  listQuery.value = {
    name: '',
    defaultStatus: undefined,
  }
  getList()
}

const handleAdd = () => {
  isEdit.value = false
  Object.assign(form, {
    id: undefined,
    name: '',
    growthPoint: 0,
    defaultStatus: 0,
    freeFreightPoint: 0,
    commentGrowthPoint: 0,
    priviledgeFreeFreight: 0,
    priviledgeSignIn: 0,
    priviledgeComment: 0,
    priviledgePromotion: 0,
    priviledgeMemberPrice: 0,
    priviledgeBirthday: 0,
    note: '',
  })
  dialogVisible.value = true
}

const handleEdit = (row: UmsMemberLevel) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.warning(t('message.operationFailed'))
    return
  }
  isEdit.value = true
  Object.assign(form, row)
  dialogVisible.value = true
}

const validateMemberLevelForm = async () => {
  if (!formRef.value) return false
  try {
    await formRef.value.validate()
  } catch {
    return false
  }
  if (form.name.trim() && Number.isSafeInteger(form.growthPoint) && form.growthPoint >= 0) return true
  ElMessage.warning(t('message.operationFailed'))
  return false
}

const saveMemberLevel = async () => {
  if (isEdit.value) {
    const id = form.id
    if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) throw new Error('Invalid member level ID')
    await updateMemberLevelAPI(id, form)
    ElMessage.success(t('common.updateSuccess'))
    return
  }
  await createMemberLevelAPI(form)
  ElMessage.success(t('common.createSuccess'))
}

const handleSubmit = async () => {
  if (submitLoading.value || !await validateMemberLevelForm()) return
  submitLoading.value = true
  try {
    await saveMemberLevel()
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    console.error('Failed to save member level:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    submitLoading.value = false
  }
}

const handleDelete = async (row: UmsMemberLevel) => {
  const id = row.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return ElMessage.warning(t('message.operationFailed'))
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteMemberLevel'), t('dialog.title'), { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' })
    await deleteMemberLevelAPI(id)
    ElMessage.success(t('common.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to delete member level:', error)
    ElMessage.error(t('common.deleteFailed'))
  }
}

onMounted(() => {
  getList()
})
</script>

<style scoped>
.member-level-container {
  padding: 20px;
}

.filter-card {
  margin-bottom: 20px;
}

.table-card .toolbar {
  margin-bottom: 16px;
}
</style>
