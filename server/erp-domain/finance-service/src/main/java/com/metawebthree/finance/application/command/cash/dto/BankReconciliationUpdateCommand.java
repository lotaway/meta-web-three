package com.metawebthree.finance.application.command.cash.dto;

import java.math.BigDecimal;
import java.time.LocalDate;
import java.util.List;

public class BankReconciliationUpdateCommand {
    private Long bankAccountId;
    private LocalDate statementDate;
    private LocalDate statementEndDate;
    private BigDecimal bankBalance;
    private BigDecimal bookBalance;
    private String remark;
    private List<BankReconciliationCreateCommand.ReconciliationItemCreateCommand> items;

    public Long getBankAccountId() { return bankAccountId; }
    public void setBankAccountId(Long bankAccountId) { this.bankAccountId = bankAccountId; }
    public LocalDate getStatementDate() { return statementDate; }
    public void setStatementDate(LocalDate statementDate) { this.statementDate = statementDate; }
    public LocalDate getStatementEndDate() { return statementEndDate; }
    public void setStatementEndDate(LocalDate statementEndDate) { this.statementEndDate = statementEndDate; }
    public BigDecimal getBankBalance() { return bankBalance; }
    public void setBankBalance(BigDecimal bankBalance) { this.bankBalance = bankBalance; }
    public BigDecimal getBookBalance() { return bookBalance; }
    public void setBookBalance(BigDecimal bookBalance) { this.bookBalance = bookBalance; }
    public String getRemark() { return remark; }
    public void setRemark(String remark) { this.remark = remark; }
    public List<BankReconciliationCreateCommand.ReconciliationItemCreateCommand> getItems() { return items; }
    public void setItems(List<BankReconciliationCreateCommand.ReconciliationItemCreateCommand> items) { this.items = items; }
}
