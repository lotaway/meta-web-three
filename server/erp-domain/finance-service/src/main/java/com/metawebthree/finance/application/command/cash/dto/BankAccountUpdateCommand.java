package com.metawebthree.finance.application.command.cash.dto;

public class BankAccountUpdateCommand {
    private String accountName;
    private String remark;

    public String getAccountName() { return accountName; }
    public void setAccountName(String accountName) { this.accountName = accountName; }
    public String getRemark() { return remark; }
    public void setRemark(String remark) { this.remark = remark; }
}
